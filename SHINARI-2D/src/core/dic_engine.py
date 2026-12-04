"""
dic_engine.py
=============
DIC backend abstraction layer.

Available backends:
  - OpenCVBackend : Template matching (ZNCC)
  - muDICBackend  : Full-field DIC via B-spline interpolation (uses the muDIC library)

The DICEngine class automatically selects a backend based on DICParameters.method.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import warnings
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import (
    Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Protocol, Tuple,
)

from src.i18n import tr
from src.core.input_errors import ImagingUserError
from src.core.global_motion import GlobalMotionEstimate, GlobalMotionTracker

import cv2
import numpy as np

from src.core.progressive_dic import (
    ProgressivePointMatch,
    match_progressive_point,
    progressive_subset_config_from_params,
    validate_progressive_parameters,
)

logger = logging.getLogger(__name__)


ICGN_INTERP_DEFAULT = "bspline5"
# Candidate-switch development values: delta, Zmin, G, K, and exclusion radius.
# Independent evaluation is still required. The radius must match the radius 3
# used by correlation_rematch._distinct_peaks.
ICGN_CANDIDATE_INTERPOLATIONS = ("bspline5",)
ICGN_CANDIDATE_TRIGGER_DELTA = 0.02
ICGN_CANDIDATE_MIN_ZNCC = 0.99
ICGN_CANDIDATE_MIN_GAIN = 0.005
ICGN_CANDIDATE_LIMIT = 3
ICGN_CANDIDATE_EXCLUSION_RADIUS = 3
# Limit [px] on the translation change, along x and along y, of an IC-GN
# refinement that starts from a position matched in this image (an integer
# ZNCC peak or a progressive match; _icgn_moved_from_start). It is the
# distinct-peak radius above: peaks within 3 px along both axes are one peak,
# so a refinement that leaves that box has moved to another match than the
# one the search chose. The GPU worker's icgn_reference.PEAK_MOVE_LIMIT is
# the same value.
ICGN_PEAK_MOVE_LIMIT = float(ICGN_CANDIDATE_EXCLUSION_RADIUS)
# Largest status code of a GPU IC-GN result row (src.gpu.worker_client.
# ICGN_STATUS_MAX; worker 0.14.5 added 10 and 11, both rejections).
_GPU_ICGN_STATUS_MAX = 11
LEGACY_ICGN_INTERP_NAMES = ("bicubic", "bilinear")


def normalize_icgn_interp(value: object) -> Tuple[str, Optional[str]]:
    """Return (interpolation to use, replaced legacy name or None) for a saved setting."""
    if value is None:
        return ICGN_INTERP_DEFAULT, "bicubic"
    if str(value) in LEGACY_ICGN_INTERP_NAMES:
        return ICGN_INTERP_DEFAULT, str(value)
    return str(value), None


ICGN_INTERP_NAMES = ("bspline3", "bspline5")
_ICGN_BSPLINE_ORDERS = {"bspline3": 3, "bspline5": 5}
# A majority of three is the smallest neighbour support that outvotes one bad
# neighbour; a corner of the grid has exactly three.
_MIN_TRACKING_NEIGHBOURS = 3
# Pixels kept around a re-matched window. The largest B-spline pole of order 5
# is 0.43, so the crop edge reaches the sampled area at 0.43**24, about 2e-9.
_REMATCH_CROP_MARGIN = 24


# IC-GN shape functions (DICParameters.icgn_shape). "affine" is the first-order
# warp (u, v and their four first derivatives); "quadratic" adds the three
# second derivatives of u and of v. The engine passes the shape as the sixth
# element of its IC-GN settings tuple (see icgn_settings_shape); a five-element
# tuple, as built before the quadratic shape existed, means affine.
ICGN_SHAPE_AFFINE = "affine"
ICGN_SHAPE_QUADRATIC = "quadratic"
ICGN_SHAPES = (ICGN_SHAPE_AFFINE, ICGN_SHAPE_QUADRATIC)
# Width of a point's warp as the engine keeps and carries it: (u, v, du/dx,
# du/dy, dv/dx, dv/dy), followed for the quadratic shape by (d2u/dx2,
# d2u/dxdy, d2u/dy2, d2v/dx2, d2v/dxdy, d2v/dy2).
ICGN_AFFINE_WARP_WIDTH = 6
ICGN_QUADRATIC_WARP_WIDTH = 12


def icgn_shape_is_quadratic(shape: object) -> bool:
    """True for the quadratic shape function, False for affine; raise otherwise."""
    if shape == ICGN_SHAPE_QUADRATIC:
        return True
    if shape == ICGN_SHAPE_AFFINE:
        return False
    raise ValueError(
        tr("icgn_shape='{icgn_shape}' は無効です。有効値: {valid_shape}").format(
            icgn_shape=shape, valid_shape=ICGN_SHAPES
        )
    )


def icgn_settings_shape(icgn) -> str:
    """The shape function of an engine IC-GN settings tuple (affine when absent)."""
    if icgn is None or len(icgn) < 6:
        return ICGN_SHAPE_AFFINE
    return str(icgn[5])


def icgn_warp_width(shape: object) -> int:
    """Width of a point's carried warp for the shape function ``shape``."""
    return (ICGN_QUADRATIC_WARP_WIDTH if icgn_shape_is_quadratic(shape)
            else ICGN_AFFINE_WARP_WIDTH)


def shift_quadratic_warp(warp, dx: float, dy: float):
    """Move a quadratic warp (engine layout, 12 values) by (dx, dy) in the reference.

    The displacement field of the warp, u(x, y) = u + u_x x + u_y y +
    u_xx x^2/2 + u_xy x y + u_yy y^2/2 (and likewise v), is re-expanded about
    the point (dx, dy): the displacement and first derivatives there, with the
    same second derivatives. Exact for a quadratic field; the affine
    prediction is the same with the second derivatives at zero.
    """
    u, v, ux, uy, vx, vy, uxx, uxy, uyy, vxx, vxy, vyy = (float(value) for value in warp)
    return (
        u + ux * dx + uy * dy + 0.5 * uxx * dx * dx + uxy * dx * dy + 0.5 * uyy * dy * dy,
        v + vx * dx + vy * dy + 0.5 * vxx * dx * dx + vxy * dx * dy + 0.5 * vyy * dy * dy,
        ux + uxx * dx + uxy * dy,
        uy + uxy * dx + uyy * dy,
        vx + vxx * dx + vxy * dy,
        vy + vxy * dx + vyy * dy,
        uxx, uxy, uyy, vxx, vxy, vyy,
    )


def _precomp_is_quadratic(precomp) -> bool:
    """Whether an IC-GN precomp (``_icgn_precompute``) has the quadratic shape."""
    try:
        sd = precomp[2]
    except (TypeError, IndexError, KeyError):
        return False
    rows = getattr(sd, "shape", None)
    return bool(rows) and rows[0] == 12


def _shape_args(shape) -> tuple:
    """Positional shape argument of the precompute helpers: none for affine.

    Affine calls keep the earlier signature, so code that replaces these
    helpers (tests, older callers) receives the same arguments as before.
    """
    return () if shape == ICGN_SHAPE_AFFINE else (shape,)


def _quad_kw(quad) -> dict:
    """``quad_out`` keyword of ``_icgn_refine``: only for a quadratic refinement."""
    return {} if quad is None else {"quad_out": quad}


def _quadratic_warp_matrix(q) -> np.ndarray:
    """6x6 matrix of a quadratic warp for the IC-GN composition.

    ``q`` is the solver order (u, u_x, u_y, u_xx, u_xy, u_yy, v, v_x, v_y,
    v_xx, v_xy, v_yy). The warp maps the subset offset (xi, eta) to
    xi' = u + (1 + u_x) xi + u_y eta + u_xx xi^2/2 + u_xy xi eta + u_yy eta^2/2
    and eta' likewise. The matrix acts on the monomials (xi^2, xi eta, eta^2,
    xi, eta, 1): rows 3 and 4 are xi' and eta' exactly, row 5 is 1, and rows
    0-2 are xi'^2, xi' eta' and eta'^2 truncated after the second order, so
    that composition and inversion become matrix products and an inverse.
    Gao et al. (2015), https://doi.org/10.1016/j.optlaseng.2014.05.013.
    """
    u, ux, uy, uxx, uxy, uyy, v, vx, vy, vxx, vxy, vyy = (float(value) for value in q)
    a = 1.0 + ux
    b = uy
    c = vx
    d = 1.0 + vy
    return np.array([
        [a * a + u * uxx, 2.0 * a * b + 2.0 * u * uxy, b * b + u * uyy,
         2.0 * u * a, 2.0 * u * b, u * u],
        [a * c + 0.5 * (u * vxx + v * uxx), a * d + b * c + u * vxy + v * uxy,
         b * d + 0.5 * (u * vyy + v * uyy), u * c + v * a, u * d + v * b, u * v],
        [c * c + v * vxx, 2.0 * c * d + 2.0 * v * vxy, d * d + v * vyy,
         2.0 * v * c, 2.0 * v * d, v * v],
        [0.5 * uxx, uxy, 0.5 * uyy, a, b, u],
        [0.5 * vxx, vxy, 0.5 * vyy, c, d, v],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _compose_quadratic_update(q, dq):
    """The IC-GN update W(q) <- W(q) o W(dq)^-1 of a quadratic warp, or None.

    Both warps are in the solver order of ``_quadratic_warp_matrix``. The
    update is ``M(q) @ inv(M(dq))``; the warp is read back from rows 3 and 4
    (twice the stored halves for the second derivatives). None when the
    increment's matrix cannot be inverted or the result is not finite.
    """
    try:
        composed = _quadratic_warp_matrix(q) @ np.linalg.inv(_quadratic_warp_matrix(dq))
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(composed)):
        return None
    return np.array([
        composed[3, 5], composed[3, 3] - 1.0, composed[3, 4],
        2.0 * composed[3, 0], composed[3, 1], 2.0 * composed[3, 2],
        composed[4, 5], composed[4, 3], composed[4, 4] - 1.0,
        2.0 * composed[4, 0], composed[4, 1], 2.0 * composed[4, 2],
    ], dtype=np.float64)


def _icgn_warp_folds(ux, uy, vx, vy, second=None, xi=None, eta=None) -> bool:
    """True when an IC-GN warp turns the subset over somewhere.

    The mapping of the subset offset (xi, eta) is (xi + u(xi, eta), eta +
    v(xi, eta)). Its Jacobian has J11 = 1 + u_x + u_xx xi + u_xy eta, J12 =
    u_y + u_xy xi + u_yy eta, J21 = v_x + v_xx xi + v_xy eta and J22 = 1 +
    v_y + v_xy xi + v_yy eta, each summed left to right; det = J11 J22 - J12
    J21. ``second`` holds (u_xx, u_xy, u_yy, v_xx, v_xy, v_yy) of a quadratic
    warp, whose determinant is evaluated at the subset offsets ``xi``/``eta``
    (every pixel the refinement samples); an affine warp (``second`` None) has
    one determinant. A determinant that is zero, negative or not finite at
    any of them folds the subset: that is not a deformation, whatever the
    ZNCC. The GPU worker's icgn_reference.warp_min_jacobian_det evaluates the
    same expressions.
    """
    if second is None:
        det = (1.0 + ux) * (1.0 + vy) - uy * vx
        return not (math.isfinite(det) and det > 0.0)
    uxx, uxy, uyy, vxx, vxy, vyy = second
    with np.errstate(invalid="ignore", over="ignore"):
        j11 = 1.0 + ux + uxx * xi + uxy * eta
        j12 = uy + uxy * xi + uyy * eta
        j21 = vx + vxx * xi + vxy * eta
        j22 = 1.0 + vy + vxy * xi + vyy * eta
        det = j11 * j22 - j12 * j21
    return not (bool(np.all(np.isfinite(det))) and float(det.min()) > 0.0)


def _icgn_moved_from_start(u, v, p_init, limit: float = ICGN_PEAK_MOVE_LIMIT) -> bool:
    """True when a refined translation left its start by more than ``limit`` px.

    ``u``, ``v`` are the refined translation and ``p_init[0]``, ``p_init[3]``
    the starting one, both relative to the same warp origin. The test is
    along x and along y separately (the box of the distinct-peak radius). It
    applies to refinements that start from a position matched in this image
    (an integer ZNCC peak or a progressive match); a predicted start (the
    neighbour-seeded retry, a carried start, an adaptive reference's tracked
    position) has its own limit. A non-finite translation counts as moved.
    """
    du = float(u) - float(p_init[0])
    dv = float(v) - float(p_init[3])
    return not (abs(du) <= limit and abs(dv) <= limit)


def icgn_bspline_order(interp: object) -> int:
    """Return the B-spline order of an IC-GN interpolation name, or raise ValueError."""
    if isinstance(interp, str) and interp in _ICGN_BSPLINE_ORDERS:
        return _ICGN_BSPLINE_ORDERS[interp]
    if isinstance(interp, str) and interp in LEGACY_ICGN_INTERP_NAMES:
        raise ValueError(
            tr(
                "icgn_interp='{icgn_interp}' は廃止されました。"
                "'bspline5' または 'bspline3' を指定してください。"
            ).format(icgn_interp=interp)
        )
    raise ValueError(
        tr("icgn_interp='{icgn_interp}' は無効です。有効値: {valid_interp}").format(
            icgn_interp=interp, valid_interp=ICGN_INTERP_NAMES
        )
    )


INTENSITY_MODE_EXTRA_KEY = "intensity_mode"
INTENSITY_MODE_NATIVE = "native"
NATIVE_INTENSITY_TARGET_STD = 64.0
NATIVE_INTENSITY_SCALE_LOG2_LIMIT = 100
INTENSITY_STAGE_BEFORE_PREPROCESS = "before_preprocess"
INTENSITY_STAGE_AFTER_PREPROCESS = "after_preprocess"
INTENSITY_STAGE_NONE = "none"
INTENSITY_MODE_EIGHT_BIT_UNITS = "eight_bit_units"
EIGHT_BIT_UNIT_DTYPES = (np.dtype(np.uint8), np.dtype(np.float32))


@dataclass(frozen=True)
class IntensityNormalization:
    """One reference-derived intensity mapping shared by every frame."""

    offset: float
    scale_log2: int
    region_xywh: Tuple[int, int, int, int]
    source_dtype: str
    finite_pixel_count: int
    stage: str


def intensity_mode_is_native(params) -> bool:
    return (isinstance(params.extra, dict)
            and params.extra.get(INTENSITY_MODE_EXTRA_KEY) == INTENSITY_MODE_NATIVE)


def native_intensity_region(params, roi):
    """Bound the pixels used by fixed local matching; None means full image.

    Moving reference points, searches that follow carried solutions and
    global filters do not have a fixed local support. Keep full-image
    validation on those paths rather than treating pixels they can read as
    unused.
    """
    if (roi is None or params is None or params.method != "TplMatch"
            or params.update_reference or params.adaptive_reference
            or getattr(params, "fixed_reference_carryover", False)
            or params.global_motion_comp or params.subpixel_method == "icgn"
            or params.preprocess_blur_sigma > 0 or params.preprocess_static_layer):
        return None
    x, y, width, height = roi
    if width <= 0 or height <= 0:
        return None
    progressive = progressive_subset_config_from_params(params)
    size = (progressive.start_subset_size if progressive.enabled
            else params.subset_size)
    # Progressive local searches are also bounded by the capture range.
    margin = int(size) // 2 + int(params.search_range)
    return (x - margin, y - margin, width + 2 * margin, height + 2 * margin)


def _intensity_region_view(array: np.ndarray, region) -> np.ndarray:
    if region is None:
        return array
    x, y, width, height = region
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(array.shape[1], x + width), min(array.shape[0], y + height)
    if x1 <= x0 or y1 <= y0:
        return array
    return array[y0:y1, x0:x1]


def to_native_float32(image: np.ndarray, *, region=None) -> np.ndarray:
    """Preserve source values in the type accepted by OpenCV matching."""
    if image.dtype == np.float32:
        return image
    if image.dtype in (np.uint8, np.uint16, np.float64):
        with np.errstate(over="ignore"):
            converted = image.astype(np.float32)
        if image.dtype == np.float64:
            # Opacity is excluded from the intensity domain, as in the loader.
            source = image[..., :3] if image.ndim == 3 and image.shape[-1] == 4 else image
            result = converted[..., :3] if source is not image else converted
            # Most images need only the compact cast-result finite scan.
            if not np.isfinite(result).all():
                overflow = np.isfinite(source) & ~np.isfinite(result)
                if np.any(_intensity_region_view(overflow, region)):
                    raise ImagingUserError(tr(
                        "画像の有限な画素値が float32 で扱える範囲を超えています。\n"
                        "float32 で扱える値に変換した画像を用意してから、もう一度解析してください。"
                    ))
                # Only newly overflowing, unused pixels are neutralized. Source
                # NaN/Inf and opacity retain their existing loader semantics.
                result[overflow] = 0.0
        return converted
    raise ValueError(tr("元の値のままの解析に使えない画素の型です: {dtype}（使える型: uint8, uint16, float32, float64）").format(dtype=image.dtype))


def compute_intensity_normalization(
    gray_f32: np.ndarray, roi, *, integer_source: bool, source_dtype: str, stage: str,
) -> IntensityNormalization:
    """Center the reference ROI and scale its contrast by a power of two."""
    if stage not in (INTENSITY_STAGE_BEFORE_PREPROCESS, INTENSITY_STAGE_AFTER_PREPROCESS):
        raise ValueError(f"unsupported intensity stage: {stage}")
    height, width = gray_f32.shape
    x0 = y0 = 0
    x1, y1 = width, height
    if roi is not None:
        x, y, w, h = roi
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + w), min(height, y + h)
        if x1 <= x0 or y1 <= y0:
            x0 = y0 = 0
            x1, y1 = width, height
    region = gray_f32[y0:y1, x0:x1].astype(np.float64)
    finite = region[np.isfinite(region)]
    offset = 0.0
    scale_log2 = 0
    if finite.size:
        mean = float(np.mean(finite))
        std = float(np.std(finite))
        offset = float(np.float32(np.rint(mean) if integer_source else mean))
        if math.isfinite(std) and std > 0:
            k = int(math.floor(math.log2(NATIVE_INTENSITY_TARGET_STD / std)))
            scale_log2 = max(-NATIVE_INTENSITY_SCALE_LOG2_LIMIT,
                             min(NATIVE_INTENSITY_SCALE_LOG2_LIMIT, k))
    return IntensityNormalization(
        offset=offset, scale_log2=scale_log2,
        region_xywh=(x0, y0, x1 - x0, y1 - y0),
        source_dtype=source_dtype, finite_pixel_count=int(finite.size), stage=stage,
    )


def apply_intensity_normalization(
    gray_f32: np.ndarray, norm: IntensityNormalization, *, region=None,
) -> np.ndarray:
    """Apply the fixed mapping without modifying the input array."""
    try:
        with np.errstate(over="raise"):
            out = gray_f32 - np.float32(norm.offset)
            if norm.scale_log2 != 0:
                out *= np.float32(2.0 ** norm.scale_log2)
    except FloatingPointError as exc:
        if region is not None:
            with np.errstate(over="ignore"):
                out = gray_f32 - np.float32(norm.offset)
                if norm.scale_log2 != 0:
                    out *= np.float32(2.0 ** norm.scale_log2)
            overflow = np.isfinite(gray_f32) & ~np.isfinite(out)
            if not np.any(_intensity_region_view(overflow, region)):
                out[overflow] = 0.0
                return out
        raise ImagingUserError(tr(
            "画像の値が明るさの変換で扱える範囲を超えました。\n"
            "入力画像と補正値を確認してから、もう一度解析してください。"
        )) from exc
    return out


def _intensity_normalization_record(norm: IntensityNormalization) -> dict:
    return {
        "mode": (INTENSITY_MODE_NATIVE if norm.stage == INTENSITY_STAGE_BEFORE_PREPROCESS
                 else INTENSITY_MODE_EIGHT_BIT_UNITS),
        "stage": norm.stage,
        "offset": norm.offset,
        "scale_log2": norm.scale_log2,
        "region_xywh": list(norm.region_xywh),
        "source_dtype": norm.source_dtype,
        "finite_pixel_count": norm.finite_pixel_count,
    }


def reference_intensity_normalization(reference_image: np.ndarray, roi, params=None) -> Optional[dict]:
    """Report the engine's fixed mapping, including preprocessing when supplied."""
    source = np.asarray(reference_image)
    # Historical Lucas-Kanade results did not use this normalization. Keep
    # their metadata readable without making the retired method executable.
    if params is not None and params.method in ("muDIC", "OpticalFlow"):
        return None
    if params is None or intensity_mode_is_native(params):
        region = native_intensity_region(params, roi)
        native = (to_native_float32(source) if region is None
                  else to_native_float32(source, region=region))
        gray = OpenCVBackend._to_gray(native)
        norm = compute_intensity_normalization(
            gray, roi, integer_source=(source.dtype.kind in "ui") and (source.ndim == 2),
            source_dtype=str(source.dtype), stage=INTENSITY_STAGE_BEFORE_PREPROCESS,
        )
    else:
        gray = OpenCVBackend._to_gray(source)
        gray = preprocess_for_dic(gray, params)
        if gray.dtype not in EIGHT_BIT_UNIT_DTYPES:
            return None
        norm = compute_intensity_normalization(
            to_native_float32(gray), roi, integer_source=(gray.dtype.kind in "ui"),
            source_dtype=str(gray.dtype), stage=INTENSITY_STAGE_AFTER_PREPROCESS,
        )
    return _intensity_normalization_record(norm)


def _auto_n_workers() -> int:
    """Resolve the hardware policy, with a bounded logical-core fallback.

    The fallback uses 75% of logical cores, limited to 1..16 workers.
    This is a scheduling heuristic; throughput depends on workload and CPU.
    """
    try:
        from src.core.hardware import detect_cached
        return detect_cached().subset_thread_workers()
    except Exception:
        n = os.cpu_count() or 4
        return max(1, min(16, int(n * 0.75)))


def resolve_subset_workers(params, *, worker_limit: Optional[int] = None) -> int:
    """Resolve the point-worker request without increasing a batch job's limit.

    Batch scheduling supplies a ceiling, not a replacement for a user's
    explicit worker count. Keep automatic selection common to GUI and batch.
    Updated-reference and carry-over kernels perform many small native calls
    on images analysed one after another, so their automatic thread ceiling
    is lower than the fixed-reference estimate.
    """
    requested = int(params.n_workers)
    workers = _auto_n_workers() if requested <= 0 else requested
    try:
        environment_override = int(os.environ.get("SHINARI_SUBSET_WORKERS", "0")) > 0
    except (TypeError, ValueError):
        environment_override = False
    if requested <= 0 and not environment_override and params.method == "TplMatch":
        if (params.subpixel_method == "icgn"
                and (params.update_reference or params.adaptive_reference
                     or getattr(params, "fixed_reference_carryover", False))):
            workers = min(workers, 2)
    if worker_limit is not None:
        workers = min(workers, max(1, int(worker_limit)))
    return max(1, workers)


# ============================================================
# Parameter / result dataclasses
# ============================================================

def icgn_gradient_reference_supported(*, update_reference, adaptive_reference,
                                      fixed_reference_carryover, global_motion_comp,
                                      icgn_seed_retry=True):
    """Whether the reference and search strategy retains subset gradients."""
    return (not update_reference and not adaptive_reference
            and (fixed_reference_carryover or (icgn_seed_retry and not global_motion_comp)))


@dataclass
class DICParameters:
    """DIC analysis parameters. Holds fields common to all backends plus per-backend fields."""

    # --- For the OpenCV backend ---
    subset_size: int = 21        # subset side length [px] (odd recommended)
    step_size: int = 10          # grid step [px]
    search_range: int = 15       # search window radius [px] (TplMatch only)
    update_reference: bool = False  # True: sequential update (for large deformation)

    # Global motion compensation predicts each subset's search centre from
    # an image-only similarity trajectory (translation, rotation and scale).
    # Search prediction is independent of the reference update policy.
    # Fixed-reference DIC can run frame-parallel after preparing the trajectory;
    # updated references retain chronological DIC and within-frame parallelism.
    # Supported by TplMatch.
    global_motion_comp: bool = False

    # Adaptive reference update (per-subset, ZNCC-gated): retain the current
    # template while correlation is high, and update at an accepted tracked
    # position when correlation falls below the update threshold. This can
    # extend tracking under deformation, but updates can accumulate error.
    # Below the minimum score, retain the template and count a failure;
    # after K consecutive failures the point remains lost (NaN). A match that
    # leaves the point's grid neighbours is reviewed before it can move the
    # point or its template (see OpenCVBackend._review_adaptive_jumps).
    # Displacement is relative to frame0. TplMatch only; this mode overrides
    # update_reference, can use global_motion_comp, and requires sequential frames.
    adaptive_reference: bool = False
    adaptive_update_threshold: float = 0.7   # attempt a template update once ZNCC drops below this
    adaptive_min_correlation: float = 0.4    # below this, do not update; count as a failure instead
    adaptive_max_fail: int = 5               # K consecutive failures -> lost (NaN)

    # Fixed reference with the previous solution carried over: every image is
    # matched against the reference image and its unchanged subset templates,
    # but each point starts from its accepted solution in the previously
    # analysed image (IC-GN: displacement and the four displacement gradients;
    # parabola/Gaussian: position only) instead of a new search around the
    # reference grid. A point without an accepted previous solution starts
    # from a grid neighbour's, and only a start that fails or loses
    # correlation (CARRY_RESEARCH_DROP) is searched within search_range of its
    # predicted position. search_range is then the motion
    # allowed between two analysed images, not a limit on cumulative
    # displacement. Accepted solutions that disagree with their neighbours'
    # step are re-solved from a neighbour, and an IC-GN solution more than
    # CARRY_NEIGHBOUR_DEV from its neighbours' prediction is solved again from
    # that prediction (the higher ZNCC is kept; see _match_carryover). Images have
    # a serial dependency, so frame parallelism is not used. TplMatch only;
    # it replaces update_reference/adaptive_reference. With progressive
    # subset reduction, IC-GN runs the progressive chain for every
    # point around its predicted position, with templates warped by the
    # start's gradients, before the final IC-GN, and a solution that neither
    # continues the point's previous solution nor is confirmed by anchored
    # neighbours is withdrawn (_carryover_trust_review); with Parabola/Gaussian
    # only a point that would be searched again runs the chain
    # (_match_progressive_carryover_point). The incremental initial guess is the
    # field-value initialization of DICe (Sandia National Laboratories,
    # https://github.com/dicengine/dice); this is an independent implementation.
    fixed_reference_carryover: bool = False

    # --- Method selection ---
    # "TplMatch"    : template matching (ZNCC) <- default
    # "muDIC"       : muDIC B-spline full-field DIC
    # "OpticalFlow" is accepted only to read historical result provenance;
    # execution rejects it without substituting a different method.
    # References: subset correlation matching follows the principle of
    #   Sutton et al. (1983), https://doi.org/10.1016/0262-8856(83)90064-1.
    #   muDIC calls the muDIC library: Olufsen, Andersen & Fagerholt (2020),
    #   https://doi.org/10.1016/j.softx.2019.100391.
    method: str = "TplMatch"

    # --- Subpixel interpolation (TplMatch only) ---
    # "parabola" : 3-point parabolic fit (default, legacy behaviour)
    # "gaussian" : 3-point Gaussian fit (parabolic fit after taking the log).
    #              Reduces the parabolic fit's integer bias (peak locking)
    #              when the correlation peak is close to Gaussian-shaped.
    #              No peak model removes peak locking universally, so the selected
    #              method still needs to be checked against the user's image texture.
    #              References (ideas adapted; independent implementation):
    #              parabola, Debella-Gilo & Kääb (2011),
    #              https://doi.org/10.1016/j.rse.2010.08.012;
    #              Gaussian, Willert & Gharib (1991),
    #              https://doi.org/10.1007/BF00190388.
    # "icgn"     : Inverse-compositional Gauss-Newton affine refinement.
    #              Starting from the integer ZNCC peak, fits translation and
    #              four displacement gradients by minimizing ZNSSD using the
    #              selected image interpolation. Accuracy depends on texture,
    #              noise, interpolation and initialization; local false optima
    #              and interpolation bias remain possible.
    #              Hard solver failures and scores below icgn_reject_zncc use
    #              icgn_fallback, as do a final warp that folds the subset
    #              (_icgn_warp_folds) and a refinement that moved more than
    #              ICGN_PEAK_MOVE_LIMIT along x or y from a start matched in
    #              this image (_icgn_moved_from_start). Reaching the iteration
    #              cap alone is accepted if the final warp passes these gates.
    #              Fixed, sequential, global-motion and adaptive reference
    #              paths can use IC-GN. Subsets run independently in each pass.
    subpixel_method: str = "parabola"

    # --- IC-GN (only active when subpixel_method="icgn") ---
    icgn_max_iter: int = 20         # iteration cap; the final warp is subject to the ZNCC, fold and start-distance gates
    icgn_conv_tol: float = 1.0e-2   # early-stop norm of the edge-scaled warp increment [px]
    icgn_reject_zncc: float = 0.5   # reject if final ZNCC is below this; not an error bound
    icgn_interp: str = "bspline5"    # subpixel interpolation of the current frame:
    #   "bspline5" (default) / "bspline3": SciPy B-spline interpolation of order 5 / 3.
    #   Accuracy and runtime depend on the images and deformation; compare
    #   the modes using known displacements representative of the measurement.
    icgn_fallback: str = "nan"      # rejection: "nan" (missing) | "parabola" (3-point estimate)
    # Shape function of the IC-GN warp: "affine" (first order: u, v and their
    # four first derivatives) or "quadratic" (second order: also the three
    # second derivatives of u and of v; see OpenCVBackend._icgn_refine_quadratic).
    # The quadratic warp follows displacement that curves within the subset,
    # which the affine warp averages; with more parameters, image noise moves
    # the estimate more. Every IC-GN path uses the selected shape; the
    # displacement gradients reported at the subset centre keep their meaning.
    icgn_shape: str = ICGN_SHAPE_AFFINE

    # Neighbor-seeded retry (see _icgn_seed_retry_pass for its relation to
    # reliability-guided DIC): initialize a rejected point from an accepted
    # neighbor's affine warp, without repeating the integer ZNCC search.
    # The initial pass is unchanged. Retry keeps the same solver/ZNCC gate
    # and adds the prediction-distance limit below; neither gate proves that
    # the selected texture match is correct.
    # Active only for fixed-reference IC-GN; outside the carry-over path it also needs
    # icgn_fallback="nan", no GMC and no progressive reduction. Each retry round reads a
    # snapshot of the preceding round's accepted points.
    icgn_seed_retry: bool = True
    # Prediction-consistency gate [px]: rejects the retry's returned result
    # if it deviates from the neighboring warp's prediction by more than
    # max_dev. Under large rotation, even a false local solution can retain a
    # high ZNCC, so the ZNCC threshold alone cannot filter it out; without
    # this gate, a mis-converged point becomes the seed for
    # the next round and errors can cascade.  The 2.0px limit is a conservative
    # product guard against a rescue jumping to another texture peak, not a
    # universal accuracy threshold.
    icgn_seed_retry_max_dev: float = 2.0

    # Capture the existing correction detector at analysis time. Sparse image
    # candidates cover every flag from this detector, including missing UV.
    # A later detector that adds unprocessed flags requires a new analysis;
    # correction falls back to its ordinary polynomial path in that case.
    rematch_outlier_threshold: float = 2.0
    rematch_outlier_epsilon: float = 0.1

    # --- For the muDIC backend ---
    # Legacy field names retained for project/preset compatibility.  In
    # muDIC spline mode these are B-spline control-point counts, not elements.
    n_elements_x: int = 10
    n_elements_y: int = 10
    b_spline_order: int = 3      # legacy name: B-spline polynomial degree
    mudic_seed: int = 21         # evaluation points along each B-spline axis
    mudic_tol: float = 1.0e-6    # iterative convergence tolerance
    mudic_max_iter: int = 40     # iteration cap

    # Historical Lucas-Kanade provenance only; no active solver uses these.
    lk_max_level: int = 3        # pyramid levels
    lk_max_iter: int = 30        # iteration cap
    lk_epsilon: float = 0.01     # convergence tolerance

    # --- Post-processing ---
    # Gaussian standard deviation [grid cells] for smoothing displacement
    # before strain calculation. Zero disables smoothing.
    displacement_smoothing_sigma: float = 0.0

    # Strain window for grid-based differentiation.
    # 0/1 (default) uses np.gradient: two neighboring points in the interior,
    # with one-sided differences at the outer boundary.
    # An odd number >= 3 = fits the displacement inside each grid point's
    # surrounding N x N window to the plane a0+a1*xi+a2*eta by least squares,
    # then converts its gradients (a1, a2) to the selected strain measure.
    # Missing points are omitted from the fit. Noise and attenuation depend
    # on the window and spatial correlations of the displacement errors.
    # The nominal local footprint includes smoothing and differentiation;
    # see optimizer_postprocess.nominal_strain_gauge_width_px.
    strain_window: int = 1

    # NOTE: Strain source (strain_source).
    #   "grid" (default, legacy)  : derives strain by numerically differentiating the displacement field (u,v) on the grid.
    #   "icgn_affine"             : converts the four per-subset IC-GN affine displacement gradients (du/dx, du/dy, dv/dx, dv/dy; the translation terms of the six-component warp p are not used) to strain (opt-in). With the quadratic shape function (icgn_shape) they are the first derivatives of the twelve-component warp at the subset centre; its second derivatives are not used. Its nominal local footprint is the subset width. Effective resolution and noise depend on the image and test condition and must be validated for the intended measurement.
    # Collection-path constraint: the affine gradients are collected only via the
    #   fixed-reference IC-GN neighbor-seeded retry path (subpixel_method="icgn"
    #   AND icgn_seed_retry=True AND update_reference/global_motion_comp/
    #   adaptive_reference all disabled AND icgn_fallback="nan" AND progressive
    #   subset reduction disabled), on the CPU or through a GPU provider
    #   that declares supports_icgn (its (N,12) rows carry the four gradients
    #   under the same conditions). The carry-over path
    #   (fixed_reference_carryover with IC-GN and icgn_fallback="nan") also
    #   collects them, with or without GMC. On any other path
    #   (parabola/gaussian, GMC on a plain fixed reference, adaptive reference,
    #   icgn_fallback="parabola", non-IC-GN) the
    #   affine gradients stay None, and requesting "icgn_affine" automatically
    #   is normalized to "grid" when constructing the analysis parameters (progressive subset reduction with IC-GN raises ValueError instead).
    # Notes:
    #   (a) The fitted gradient depends on the chosen image interpolation.
    #       Check displacement and strain errors on representative known
    #       deformations before selecting an interpolation mode.
    #   (b) When this source is active, NMT correction and the temporal filter
    #       transform the displacement and the four stored gradient fields
    #       separately, then reconstruct strain from the transformed gradients.
    #   (c) GPU parabola/gaussian matching does not collect the affine
    #       gradients; GPU IC-GN collects them exactly when the CPU would
    #       (icgn_seed_retry=True).
    # "icgn_affine" directly uses each subset's fitted gradient; displacement
    # smoothing, strain_window and disp_reg_lambda are not applied.
    strain_source: str = "grid"

    # Displacement regularization before grid differentiation: penalize the
    # squared discrete Laplacian (Whittaker-Henderson / Tikhonov smoothing).
    # This can attenuate both noise and genuine localized deformation.
    # Constant displacement is preserved; finite-grid boundaries can alter
    # a linear ramp despite the extrapolation padding. Lambda=0 disables it.
    # See regularize_displacement for the objective and boundary convention.
    disp_reg_lambda: float = 0.0

    # --- NOTE: Input image preprocessing (applied only to the DIC
    # computation; displayed/saved images are unaffected) ---
    # Application order: Gaussian denoise -> CLAHE. Applied consistently to
    # both the reference and current frame at the backend entry points
    # (set_reference / process_frame), so single-run / batch / frame-parallel
    # paths all get the same preprocessing. All disabled by default --
    # unchanged behaviour.
    preprocess_blur_sigma: float = 0.0   # Gaussian denoise sigma [px] (0=disabled).
                                         # May reduce independent sensor noise; can blur fine texture.
    preprocess_clahe: bool = False       # CLAHE (contrast-limited adaptive histogram equalization)
    preprocess_clahe_clip: float = 2.0   # CLAHE clip limit (higher = stronger enhancement, also amplifies noise)
    preprocess_clahe_tile: int = 8       # CLAHE tile grid size (N x N)
    # NOTE: CLAHE only supports uint8/uint16. When the reference is float32
    #       (e.g. built via multi-frame averaging), it is automatically
    #       skipped (the same decision is made for both reference and
    #       current, so consistency is preserved).

    # --- NOTE: Static layer removal ("ghost removal", fixed detector
    # contamination; applied only to the DIC computation) ---
    # Estimates the detector-fixed static layer (dust, scintillator
    # blemishes, non-uniformity/vignetting) from the whole sequence, then
    # subtracts it, weighted by a motion mask estimated from the sequence. The
    # mask cannot prove that corrected pixels contain only contamination; this
    # optional research feature can alter valid texture. False by default.
    # The estimated removal map delta / motion mask are passed via
    # params.extra['static_layer'] / ['motion_mask'] (AnalysisThread
    # estimates it once up front, and the workers receive it via pickle).
    preprocess_static_layer: bool = False        # ghost removal on/off
    preprocess_static_layer_strength: float = 1.0  # subtraction strength, 0..1
    preprocess_static_layer_method: str = "median"  # "median" | "percentile"
    preprocess_static_layer_k: int = 0           # subsample count used for estimation (0=auto:
                                                 # selected from sequence length and memory budget; >0 sets it explicitly)
    preprocess_static_layer_k_max: int = 512     # cap on the auto-selected count (more samples can take longer; accuracy is not guaranteed)
    preprocess_static_layer_lo_ratio: float = 0.35  # motion-mask lower bound (sweep/contrast ratio)
    preprocess_static_layer_hi_ratio: float = 0.60  # motion-mask upper bound
    preprocess_static_layer_detect_sigma: float = 4.0  # detection threshold for candidate fixed structure (robust-sigma multiple)

    # --- Performance ---
    # Number of parallel workers for the subset loop.
    #   0 (default) -> auto-determined from the hardware (_auto_n_workers)
    #   1            -> process the subset loop serially
    #   N            -> upper bound for the selected route and job CPU budget
    # Scheduled adaptive/sequential IC-GN may choose 2/4/8 point processes;
    # the ordinary subset loop retains its explicit thread-count behavior.
    # OpenCV calls can run outside the Python GIL. ThreadPoolExecutor can
    # overlap those calls; speedup depends on task size and thread overhead.
    n_workers: int = 0

    # NOTE: Kept only so that settings saved by older versions still load.
    # The product never reads it for execution; GPU use is chosen by
    # src.core.gpu_execution.
    use_gpu: bool = False

    # Additional settings and runtime data. Current keys include
    # strain_measure, progressive_subset, gpu_execution, and the static_layer /
    # motion_mask maps used by a running analysis; this list is not exhaustive.
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("rematch_outlier_threshold", "rematch_outlier_epsilon"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Rematch detector settings must be finite and positive")
            setattr(self, name, value)
        for name in ("subset_size", "step_size", "search_range"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(tr("サブセット幅・グリッド間隔・探索半径は整数で指定してください。"))
            if value < (0 if name == "search_range" else 1):
                raise ValueError(tr("サブセット幅とグリッド間隔は1以上、探索半径は0以上にしてください。"))
        if not isinstance(self.extra, dict):
            raise ValueError(tr("解析の追加設定は辞書形式で指定してください。"))
        valid_methods = ("TplMatch", "OpticalFlow", "muDIC")
        if self.method not in valid_methods:
            raise ValueError(
                tr("method='{method}' は無効です。有効値: {valid_methods}").format(method=self.method, valid_methods=valid_methods)
            )
        valid_subpixel = ("parabola", "gaussian", "icgn")
        if self.subpixel_method not in valid_subpixel:
            raise ValueError(
                tr("subpixel_method='{subpixel_method}' は無効です。有効値: {valid_subpixel}").format(subpixel_method=self.subpixel_method, valid_subpixel=valid_subpixel)
            )
        icgn_bspline_order(self.icgn_interp)
        icgn_shape_is_quadratic(self.icgn_shape)
        valid_fallback = ("nan", "parabola")
        if self.icgn_fallback not in valid_fallback:
            raise ValueError(
                tr("icgn_fallback='{icgn_fallback}' は無効です。有効値: {valid_fallback}").format(icgn_fallback=self.icgn_fallback, valid_fallback=valid_fallback)
            )
        valid_strain_source = ("grid", "icgn_affine")
        if self.strain_source not in valid_strain_source:
            raise ValueError(
                tr("strain_source='{strain_source}' は無効です。有効値: {valid_strain_source}").format(strain_source=self.strain_source, valid_strain_source=valid_strain_source)
            )
        # Keep recorded parameters equal to the path that will actually run.
        # Alternative backends do not expose IC-GN affine gradients; muDIC
        # also has no whole-image compensation, and adaptive reference is a
        # ZNCC-only strategy.  Older presets can contain these combinations,
        # so normalize them at the core boundary as well as in the GUI.
        if self.method != "TplMatch" and self.strain_source != "grid":
            logger.warning(
                "%s はIC-GN勾配ひずみに対応しないため、格子微分へ戻します。",
                self.method,
            )
            self.strain_source = "grid"
        if self.method == "muDIC" and self.global_motion_comp:
            logger.warning(
                "muDIC は大域動き補償に対応しないため無効化します。"
            )
            self.global_motion_comp = False
        if self.method != "TplMatch" and self.adaptive_reference:
            logger.warning(
                "%s は適応参照更新に対応しないため無効化します。",
                self.method,
            )
            self.adaptive_reference = False
        if self.method != "TplMatch" and self.fixed_reference_carryover:
            logger.warning(
                "%s は逐次初期値更新に対応しないため無効化します。",
                self.method,
            )
            self.fixed_reference_carryover = False

        # Reference-update policies are exclusive; search prediction is an
        # independent option. Preserve adaptive precedence over sequential.
        # Carrying the previous solution keeps the reference fixed, so it
        # takes precedence over both reference-updating strategies.
        if self.fixed_reference_carryover:
            self.adaptive_reference = False
            self.update_reference = False
        if self.adaptive_reference:
            self.update_reference = False
        if self.method == "muDIC":
            degree = int(self.b_spline_order)
            if (int(self.n_elements_x) < degree + 1
                    or int(self.n_elements_y) < degree + 1):
                raise ValueError(
                    tr("muDICのB-spline制御点数は、X・Yとも次数+1以上が必要です。")
                )
        # The strain measure travels in `extra` (see params_strain_measure).
        # Unknown measures fall back to engineering for preset compatibility.
        requested_measure = self.extra.get("strain_measure")
        if requested_measure is not None:
            if str(requested_measure) not in STRAIN_MEASURES:
                logger.warning(
                    "strain_measure=%r は無効です。engineering として扱います。",
                    requested_measure)
                self.extra["strain_measure"] = STRAIN_MEASURE_ENGINEERING
        if self.subset_size % 2 == 0:
            logger.warning("subset_size は奇数を推奨します。%d -> %d に補正します。",
                           self.subset_size, self.subset_size + 1)
            self.subset_size += 1
        # strain_window: 0/1=legacy (np.gradient). 2 and above is normalized to odd (a window center is required).
        sw = int(self.strain_window)
        if sw < 0:
            sw = 1
        if sw >= 2 and sw % 2 == 0:
            logger.warning("strain_window は奇数を推奨します。%d -> %d に補正します。",
                           sw, sw + 1)
            sw += 1
        self.strain_window = sw
        # disp_reg_lambda must be non-negative. Negative values are clamped to 0 (disabled).
        if float(self.disp_reg_lambda) < 0:
            self.disp_reg_lambda = 0.0
        # Progressive subset matching travels in extra so the dataclass field
        # list used by existing presets and optimizer certification does not
        # change. Missing/OFF is a complete no-op.
        validate_progressive_parameters(self)
        if self.strain_source == "icgn_affine" and (
            self.subpixel_method != "icgn" or self.icgn_fallback != "nan"
            or not icgn_gradient_reference_supported(
                update_reference=self.update_reference, adaptive_reference=self.adaptive_reference,
                fixed_reference_carryover=self.fixed_reference_carryover,
                global_motion_comp=self.global_motion_comp, icgn_seed_retry=self.icgn_seed_retry,
            )
        ):
            logger.warning("Selected tracking settings do not retain IC-GN gradients; using grid strain.")
            self.strain_source = "grid"


class RetiredDICMethodError(ValueError):
    """A saved historical method cannot be used for a new analysis.

    Keep legacy positional construction while distinguishing user guidance.
    """

    def __init__(self, *args, reason="optical_flow"):
        super().__init__(*args)
        self.reason = reason


def validate_active_dic_method(params: DICParameters) -> None:
    """Keep saved provenance readable without silently changing its solver."""
    if params.method == "OpticalFlow":
        raise RetiredDICMethodError(tr(
            "Lucas-Kanadeによる解析は廃止されました。\n"
            "ZNCCを選び、設定を保存し直してください。"
        ))
    if (params.method == "TplMatch" and params.update_reference
            and not params.adaptive_reference
            and params.subpixel_method in ("parabola", "gaussian")):
        raise RetiredDICMethodError(tr(
            "逐次参照の放物線・ガウスは廃止されました。\n"
            "［逐次初期値更新］またはIC-GNを選び、設定を保存し直してください。"
        ), reason="sequential_peak_fit")
    valid_methods = ("TplMatch", "muDIC")
    if params.method not in valid_methods:
        raise ValueError(tr("method='{method}' は無効です。有効値: {valid_methods}").format(
            method=params.method, valid_methods=valid_methods))


# ============================================================
# Derived strain quantities (computed from exx/eyy/exy)
# ============================================================
# Shared by the DICResult properties and the subset time-series 1D extraction
# (subset_timeseries_dialog) so **the same formula** is used in both places,
# preventing duplication/drift. The arguments work with numpy broadcasting
# whether they are scalars, 2D arrays, or 1D time series. Calling with 1D
# input (the time series for a single subset point) yields the derived
# quantity's time series in O(T) without computing the full grid (essential
# for the dialog to stay responsive).

def principal_strains(exx, eyy, exy):
    """Return the in-plane principal strains (eps1=max, eps2=min) via Mohr's circle."""
    mean = (exx + eyy) / 2.0
    disc = np.sqrt(((exx - eyy) / 2.0) ** 2 + exy ** 2)
    return mean + disc, mean - disc


def principal_angle_deg(exx, eyy, exy):
    """Return ``0.5*atan2(2*exy, exx-eyy)`` in degrees, in [-90, 90].

    The endpoints describe the same axis. For equal principal strains the
    direction is undetermined; the returned atan2 value is a convention.
    """
    return np.degrees(0.5 * np.arctan2(2.0 * exy, exx - eyy))


def ezz_incompressible_linear(exx, eyy):
    """Return the linear-incompressible out-of-plane strain ``eps_zz = -(eps_xx+eps_yy)``."""
    return -(exx + eyy)


def ezz_incompressible_finite(dudx, dvdy, dudy=0.0, dvdx=0.0):
    """Estimate engineering thickness strain under a restricted 3-D model.

    ``lambda_z = 1 / det(F_2D)`` where
    ``det(F_2D) = (1+dudx)(1+dvdy) - dudy*dvdx``.  The optional cross
    gradients keep the two-argument API backward compatible for diagonal
    deformation.  The relation assumes local volume preservation and no
    out-of-plane shear; it is not an independent thickness measurement.
    """
    denom = (1.0 + dudx) * (1.0 + dvdy) - dudy * dvdx
    with np.errstate(divide="ignore", invalid="ignore"):
        # A non-positive determinant represents a collapsed or orientation-
        # reversing in-plane map. It would require a non-physical negative
        # thickness stretch to enforce det(F_3D)=1, so mark it invalid.
        return np.where(denom > 1e-9, 1.0 / denom - 1.0, np.nan)


def gamma_eq_incompressible(exx, eyy, exy):
    """Return the von Mises equivalent shear strain (using the linear-incompressible eps_zz)."""
    ezz = ezz_incompressible_linear(exx, eyy)
    return np.sqrt(2.0 * (exx ** 2 + eyy ** 2 + ezz ** 2) + 4.0 * (exy ** 2))


@dataclass
class DICResult:
    """DIC analysis result for a single frame."""

    displacements: np.ndarray  # (rows, cols, 2): u,v [px]; NaN means unavailable
    # ZNCC alone does not identify validity: consult finite displacement.
    # Failure paths may use 0/NaN; muDIC reports NaN (no per-point ZNCC).
    correlation: np.ndarray    # (rows, cols), dimensionless [-1,1] when measured
    exx: np.ndarray            # (rows, cols): selected dimensionless strain measure
    eyy: np.ndarray            # (rows, cols): selected dimensionless strain measure
    exy: np.ndarray            # (rows, cols): tensor shear, not engineering gamma_xy
    # NOTE: grid_x/grid_y are the tracked (current-frame) absolute subset-center
    #       coordinates (= reference grid poi0 + displacement) -- NOT the
    #       reference grid itself. Use ref_x/ref_y as the base coordinates for
    #       any spatial gradient of the displacement field (affine fit,
    #       strain, comparison against a known truth field). Fitting against
    #       grid_x instead of the reference coordinates biases an affine fit
    #       under rigid rotation: its fitted deformation gradient is 2I - A^-1
    #       rather than the true gradient A, even for exact displacement.
    #       Rejected (NaN) points retain their pre-move position.
    grid_x: np.ndarray         # shape (rows, cols) tracked absolute x coordinate [px]
    grid_y: np.ndarray         # shape (rows, cols) tracked absolute y coordinate [px]
    backend: str = ""

    # NOTE: local analytical displacement gradients (legacy field names).
    # Preserves (du/dx, du/dy, dv/dx, dv/dy) obtained directly from either
    # IC-GN's affine parameters or muDIC's B-spline deformation gradient,
    # instead of discarding them and differentiating sampled displacement.
    # None when the selected path derives strain from the displacement grid.
    # Shape is (rows, cols) float64; IC-GN-rejected points (failed on both
    # the first pass and the retry) are NaN.
    # Defaults to None, so it is backward compatible with existing
    # serialization / pickle / existing tests (purely an additional field).
    affine_dudx: Optional[np.ndarray] = None
    affine_dudy: Optional[np.ndarray] = None
    affine_dvdx: Optional[np.ndarray] = None
    affine_dvdy: Optional[np.ndarray] = None
    # True only when exx/eyy/exy were computed FROM the analytical gradients
    # above.  The name is retained for project-file compatibility.  The arrays
    # can also be metadata while strain came from grid differentiation, so this
    # flag -- not merely their presence -- identifies the stored strain source.
    strain_from_affine: bool = False
    # Determinant of the in-plane deformation gradient used to compute the
    # stored strain. This preserves rotation/shear and the exact analysis-time
    # smoothing, window and regularization choices for finite incompressibility.
    inplane_jacobian: Optional[np.ndarray] = None
    # Per-frame aggregate for progressive large-to-small subset matching.
    # None means disabled or unsupported backend. Keeping this summary small
    # also makes it safe to return through frame-process parallelism.
    progressive_diagnostics: Optional[Dict[str, Any]] = None
    # Per-point side length [pixel] of the subset whose displacement was
    # returned while progressive matching was active.  This also records the
    # configured target size when the ordinary fallback produced the returned
    # value.  Zero means that no valid match supplied a displacement; None
    # means progressive matching was not active (or this is a legacy result
    # without the optional provenance).
    progressive_subset_size: Optional[np.ndarray] = None

    # Optional sparse alternatives prepared from the same fixed-reference
    # CPU IC-GN images. Raw measurements remain unchanged; correction validates
    # this source-bound evidence before considering any replacement.
    rematch_evidence: Optional[Dict[str, Any]] = None
    # 0 original image measurement, 1 image rematch, 2 polynomial estimate,
    # 3 unresolved. None preserves the provenance contract of legacy results.
    correction_source: Optional[np.ndarray] = None

    @property
    def u(self) -> np.ndarray:
        """X-direction displacement [px]"""
        return self.displacements[..., 0]

    @property
    def v(self) -> np.ndarray:
        """Y-direction displacement [px]"""
        return self.displacements[..., 1]

    @property
    def ref_x(self) -> np.ndarray:
        """Reference-grid (poi0) x coordinate [px] (recovered as grid_x - u).

        Since grid_x is the tracked absolute coordinate, use this property as
        the base for any spatial gradient of the displacement field (affine
        fit, strain, comparison against a known truth value). At rejected
        (NaN) points, grid_x has not moved, so the value is returned
        unchanged. Note: for points lost under adaptive reference, this is
        "the last position that was successfully tracked"; under
        apply_temporal_filter(recompute_strain_from_displacement=False) it deviates from poi0 by
        the amount of the filter correction.
        """
        u = self.displacements[..., 0]
        return self.grid_x - np.where(np.isfinite(u), u, 0.0)

    @property
    def ref_y(self) -> np.ndarray:
        """Reference-grid (poi0) y coordinate [px] (recovered as grid_y - v). See ref_x for details."""
        v = self.displacements[..., 1]
        return self.grid_y - np.where(np.isfinite(v), v, 0.0)

    def _deformation_gradient_components(self):
        """Return ``du/dX, du/dY, dv/dX, dv/dY`` on the reference grid."""
        affine = (
            self.affine_dudx, self.affine_dudy,
            self.affine_dvdx, self.affine_dvdy,
        )
        if self.strain_from_affine and all(a is not None for a in affine):
            return tuple(np.asarray(a, dtype=np.float64) for a in affine)

        u = np.asarray(self.u, dtype=np.float64)
        v = np.asarray(self.v, dtype=np.float64)
        ref_x = np.asarray(self.ref_x, dtype=np.float64)
        ref_y = np.asarray(self.ref_y, dtype=np.float64)
        x_axis = np.nanmedian(ref_x, axis=0)
        y_axis = np.nanmedian(ref_y, axis=1)

        def derivative(field, coords, axis):
            if (field.shape[axis] < 2 or coords.size < 2
                    or not np.all(np.isfinite(coords))
                    or np.any(np.diff(coords) == 0)):
                return np.full(field.shape, np.nan, dtype=np.float64)
            return np.gradient(field, coords, axis=axis)

        return (
            derivative(u, x_axis, 1),
            derivative(u, y_axis, 0),
            derivative(v, x_axis, 1),
            derivative(v, y_axis, 0),
        )

    # ============================================================
    # Deriving the out-of-plane strain eps_zz under the incompressibility assumption
    # ============================================================
    #
    # 2D-DIC can only measure the specimen surface's (eps_xx, eps_yy, eps_xy).
    # If a model of local volume preservation and negligible out-of-plane shear
    # is justified independently, the constraint lets us estimate eps_zz. This
    # is a model-derived quantity, not a direct 2D-DIC measurement; isotropy is
    # not required by volume preservation itself.
    #
    # Small-strain approximation (linear Cauchy strain, default)::
    #
    #     eps_xx + eps_yy + eps_zz = 0   ->   eps_zz = -(eps_xx + eps_yy)
    #
    # This relation is a small-deformation approximation. Its error depends
    # on the full in-plane deformation state, so no universal strain threshold
    # or error bound is claimed. exx/eyy hold the selected strain measure.
    # The linear relation is exact only within the infinitesimal model; for
    # Green-Lagrange components it is not a finite-volume constraint. For
    # material logarithmic strain the trace relation applies to the same
    # block-diagonal incompressible model, but its thickness value is
    # logarithmic, whereas ezz_finite always reports thickness stretch - 1.
    #
    # Finite-deformation form (engineering thickness stretch)::
    #
    #     det(F_2D)(1+eps_zz) = 1   ->
    #     eps_zz = 1/det(F_2D) - 1
    #
    # The determinant uses all four in-plane displacement gradients, so rigid
    # rotation and shear do not create a false thickness strain.

    @property
    def ezz(self) -> np.ndarray:
        """Out-of-plane strain eps_zz under the incompressibility assumption (**linear approximation**, default).

        ``eps_zz = -(eps_xx + eps_yy)``. Exact under the small-strain
        approximation, approximate for finite strain. Used by the default
        display/output.
        """
        return ezz_incompressible_linear(self.exx, self.eyy)

    @property
    def ezz_finite(self) -> np.ndarray:
        """Finite-deformation thickness-strain estimate under incompressibility.

        Uses the complete in-plane deformation-gradient determinant, including
        rotation and shear: ``eps_zz = 1/det(F_2D) - 1``.  Exactly satisfies
        ``det(F_3D)=1`` for a block-diagonal in-plane/out-of-plane map.

        A non-positive or nearly zero in-plane determinant represents a
        collapsed/orientation-reversing map and is returned as NaN.
        """
        if self.inplane_jacobian is not None:
            denom = np.asarray(self.inplane_jacobian, dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(
                    denom > 1e-9, 1.0 / denom - 1.0, np.nan
                )
        # Backward-compatible fallback for projects written before this
        # determinant was persisted. New results always store the exact field.
        dudx, dudy, dvdx, dvdy = self._deformation_gradient_components()
        return ezz_incompressible_finite(dudx, dvdy, dudy, dvdx)

    # ============================================================
    # Equivalent shear strain gamma_eq for the incompressible 3-D extension (scalar)
    # ============================================================
    #
    # 2D-DIC only measures the surface (eps_xx, eps_yy, eps_xy). Under the
    # incompressibility assumption, eps_zz = -(eps_xx + eps_yy) fills in the
    # thickness component. With eps_yz=eps_zx=0, this constructs a trace-free
    # 3D tensor whose deviatoric part equals itself. This extension follows
    # the linear incompressibility convention, including when the stored
    # in-plane components use a finite measure; it is not a general finite-
    # deformation constitutive relation.
    #
    # von Mises equivalent shear strain (gamma_eq=|gamma| under pure shear)::
    #
    #     gamma_eq = sqrt( 2(eps_xx^2 + eps_yy^2 + eps_zz^2) + 4*eps_xy^2 )
    #
    # Here eps_xy is the **tensorial shear** (this codebase's
    # self.exy = 0.5(du/dy+dv/dx) for the engineering measure).
    # - Pure shear (eps_xy=gamma/2, others 0) -> gamma_eq = |gamma|
    # - Uniaxial (eps_xx=eps, eps_yy=eps_zz=-eps/2) -> gamma_eq = sqrt(3)*|eps|
    # gamma_eq is a strain-magnitude descriptor, not dissipated energy. For
    # steady sinusoidal simple shear in linear viscoelasticity,
    # w_d = pi*G''*gamma_0^2 per unit volume and cycle (G'': loss modulus,
    # gamma_0: shear-strain amplitude). Substituting gamma_eq for
    # gamma_0 in a multiaxial field requires a separately justified constitutive model.

    @property
    def gamma_eq(self) -> np.ndarray:
        """von Mises equivalent shear strain gamma_eq (incompressibility assumption, using linear eps_zz).

        ``gamma_eq = sqrt(2(eps_xx^2+eps_yy^2+eps_zz^2) + 4*eps_xy^2)``,
        ``eps_zz = -(eps_xx+eps_yy)``. Always non-negative. gamma_eq=|gamma|
        under pure shear, sqrt(3)*|eps| under uniaxial loading with
        eps_xx=eps and eps_yy=eps_zz=-eps/2 (linear incompressible model).
        """
        return gamma_eq_incompressible(self.exx, self.eyy, self.exy)

    # ============================================================
    # In-plane principal strains eps1/eps2 and principal angle theta_p (Mohr's circle)
    # ============================================================
    #
    # Derives the in-plane principal strains from the surface
    # (eps_xx, eps_yy, eps_xy) via Mohr's circle. self.exy is the
    # **tensorial shear** of the selected strain measure. For engineering
    # strain, eps_xy = 0.5(du/dy + dv/dx) and gamma_xy=2*eps_xy.
    #
    #     mean = (eps_xx + eps_yy)/2,  disc = sqrt(((eps_xx - eps_yy)/2)^2 + eps_xy^2)
    #     eps1 = mean + disc  (maximum principal strain),  eps2 = mean - disc  (minimum principal strain)
    #     theta_p = 0.5*atan2(2*eps_xy, eps_xx - eps_yy)   (principal-axis tilt = principal-strain direction angle)
    #
    # Same formula as the per-subset CSV exporter's
    # (io_handler._subset_strain_block) eps1/eps2/phi. phi is in
    # radians, but the GUI display returns the more intuitive degrees [deg]
    # (theta_p). Both are vectorized computations from exx/eyy/exy, so a
    # DICResult after correction/filtering automatically gets the correct
    # value by applying the same formulas to the stored components.

    @property
    def e1(self) -> np.ndarray:
        """Maximum principal strain eps1 (Mohr's circle). ``eps1 = (eps_xx+eps_yy)/2 + sqrt(((eps_xx-eps_yy)/2)^2 + eps_xy^2)``."""
        return principal_strains(self.exx, self.eyy, self.exy)[0]

    @property
    def e2(self) -> np.ndarray:
        """Minimum principal strain eps2 (Mohr's circle). ``eps2 = (eps_xx+eps_yy)/2 - sqrt(((eps_xx-eps_yy)/2)^2 + eps_xy^2)``."""
        return principal_strains(self.exx, self.eyy, self.exy)[1]

    @property
    def theta_p(self) -> np.ndarray:
        """Principal-strain direction in degrees [-90, 90].

        Equal principal strains have no unique direction; atan2's value is
        retained by convention. The endpoints describe the same axis.
        """
        return principal_angle_deg(self.exx, self.eyy, self.exy)

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {
            "displacements": self.displacements,
            "correlation": self.correlation,
            "exx": self.exx,
            "eyy": self.eyy,
            "exy": self.exy,
            "grid_x": self.grid_x,
            "grid_y": self.grid_y,
        }


# ============================================================
# Displacement-field smoothing (preprocessing before strain differentiation)
# ============================================================

def _robust_linear_pad(
    f: np.ndarray, pad_r: int, pad_c: int, k: int = 5
) -> np.ndarray:
    """Pad a finite 2-D field with ordinary least-squares linear extrapolation.

    Fit each column over its first/last min(k, rows) samples and extrapolate
    top/bottom. Then do the same along rows of the expanded band, filling
    corners as well. An affine field is continued linearly when each axis
    has at least two samples (up to floating-point rounding).

    The historical function name does not denote a robust statistical fit:
    outliers can bias the line and their influence can grow with extrapolation
    distance. The caller handles missing values before invoking this helper.
    The returned array uses float32.
    """
    f64 = f.astype(np.float64)
    rows, cols = f64.shape
    out = np.empty((rows + 2 * pad_r, cols + 2 * pad_c), np.float64)
    out[pad_r:pad_r + rows, pad_c:pad_c + cols] = f64

    # --- Top/bottom edges: per-column least-squares line over the first/last k rows -> extrapolate up/down ---
    kr = min(k, rows)
    xr = np.arange(kr, dtype=np.float64)
    xmr = xr.mean()
    sxxr = ((xr - xmr) ** 2).sum() or 1.0

    def _ls_cols(block):           # block (kr, n) -> per column, (value at local row0, slope)
        ym = block.mean(0)
        slope = (((xr - xmr)[:, None]) * (block - ym)).sum(0) / sxxr
        return ym - slope * xmr, slope

    a0, sl = _ls_cols(f64[:kr, :])
    d_top = np.arange(pad_r, 0, -1)[:, None]          # out rows 0..pad_r-1 == distance pad_r..1
    out[0:pad_r, pad_c:pad_c + cols] = a0[None, :] - sl[None, :] * d_top
    aN, slN = _ls_cols(f64[rows - kr:, :][::-1])       # reverse the last k rows and apply the same formula outward
    d_bot = np.arange(1, pad_r + 1)[:, None]
    out[pad_r + rows:pad_r + rows + pad_r, pad_c:pad_c + cols] = \
        aN[None, :] - slN[None, :] * d_bot

    # --- Left/right edges: per-row least-squares line over the band that already includes the top/bottom halo -> extrapolate left/right (fills the corners too) ---
    kc = min(k, cols)
    xc = np.arange(kc, dtype=np.float64)
    xmc = xc.mean()
    sxxc = ((xc - xmc) ** 2).sum() or 1.0
    band = out[:, pad_c:pad_c + cols]

    def _ls_rows(block):           # block (m, kc) -> per row, (value at local col0, slope)
        ym = block.mean(1)
        slope = (((xc - xmc)[None, :]) * (block - ym[:, None])).sum(1) / sxxc
        return ym - slope * xmc, slope

    a0L, slL = _ls_rows(band[:, :kc])
    d_left = np.arange(pad_c, 0, -1)[None, :]
    out[:, 0:pad_c] = a0L[:, None] - slL[:, None] * d_left
    a0R, slR = _ls_rows(band[:, cols - kc:][:, ::-1])
    d_right = np.arange(1, pad_c + 1)[None, :]
    out[:, pad_c + cols:pad_c + cols + pad_c] = a0R[:, None] - slR[:, None] * d_right

    return out.astype(np.float32)


def _fill_nan_normalized(f: np.ndarray, sigma: float) -> np.ndarray:
    """Fill NaN pixels via a **normalized Gaussian convolution** (a weighted average over valid pixels only) and return the result.

    NOTE: Applying ``cv2.GaussianBlur`` directly to a displacement field with
    IC-GN rejections (fallback="nan") **spreads** the NaNs out to a kernel
    radius of ~4*sigma, leaving a large hole around the rejected points in
    the raw heatmap. This function, as a preprocessing step for smoothing,
    fills only the NaN positions using a Gaussian-weighted average of nearby
    valid values (valid-pixel values are never altered). Large NaN blobs are
    handled in up to three passes with doubled sigma; unreached positions
    use the median of the currently finite values, or zero if none exist.
    The caller (:func:`smooth_field_preserve_gradient`) restores the original
    NaN positions to NaN after smoothing, so **NaNs neither spread nor
    disappear**. Any later missing-data correction is a separate operation.

    Idea adapted from normalized convolution: Knutsson & Westin (1993),
    https://doi.org/10.1109/CVPR.1993.341081.
    """
    out = f.astype(np.float32, copy=True)
    nan_mask = ~np.isfinite(out)
    s = float(max(sigma, 1.0))
    for _ in range(3):
        if not nan_mask.any():
            return out
        w = (~nan_mask).astype(np.float32)
        fz = np.where(nan_mask, np.float32(0.0), out)
        num = cv2.GaussianBlur(fz, (0, 0), s)
        den = cv2.GaussianBlur(w, (0, 0), s)
        ok = nan_mask & (den > 1e-4)
        out[ok] = num[ok] / den[ok]
        nan_mask = ~np.isfinite(out)
        s *= 2.0
    if nan_mask.any():
        valid = out[~nan_mask]
        out[nan_mask] = float(np.median(valid)) if valid.size else 0.0
    return out


def smooth_field_preserve_gradient(
    field: np.ndarray, sigma: float
) -> np.ndarray:
    """Gaussian-smooth displacement with linear extrapolation at the edges.

    Reflecting a ramp at a boundary changes its normal gradient. To reduce
    that effect, _robust_linear_pad extends the field before GaussianBlur,
    then this function crops the original region. A finite affine field is
    preserved up to rounding when the halo covers the Gaussian support.
    The halo is capped by the available field size, so small fields or large
    sigma can still be influenced by OpenCV's reflected outer boundary.

    The extrapolation is an ordinary least-squares fit: it can propagate or
    amplify outliers. Non-finite positions are temporarily filled and restored
    as NaN afterward. No smoothing runs for sigma<=0, non-2-D input, or at
    most nine values; a single-row/column field uses GaussianBlur directly.

    Parameters
    ----------
    field : np.ndarray
        2D displacement component (u or v).
    sigma : float
        Gaussian sigma [grid units].

    Returns
    -------
    np.ndarray (float32)
        The smoothed field (same shape as the input).
    """
    f = np.asarray(field, dtype=np.float32)
    if sigma <= 0 or f.ndim != 2 or f.size <= 9:
        return f
    # NOTE: When NaNs (IC-GN-rejected points) are present, this prevents
    # GaussianBlur from spreading them out to a kernel radius of ~4*sigma.
    # The NaN positions are filled via normalized convolution before
    # smoothing, and only the original NaN positions are restored to NaN at
    # the end (i.e. NaNs neither spread nor spontaneously disappear).
    # When there are no NaNs, this is bit-identical to the legacy path.
    nan_mask = ~np.isfinite(f)
    has_nan = bool(nan_mask.any())
    if has_nan:
        f = _fill_nan_normalized(f, sigma)
    rows, cols = f.shape
    # cv2's Gaussian kernel radius is ~4*sigma in float terms. To keep the
    # convolution over the original region from reaching cv2's own edge
    # re-reflection, the field is first widened by that much via linear
    # extrapolation before cropping back.
    rad = int(np.ceil(4.0 * float(sigma))) + 1
    pad_r = min(rad, rows - 1)
    pad_c = min(rad, cols - 1)
    if pad_r < 1 or pad_c < 1:
        # An axis with fewer than 2 elements cannot be extrapolated -> fall
        # back to the legacy path (the edge is left to np.gradient's
        # one-sided difference).
        out = cv2.GaussianBlur(f, (0, 0), sigma)
    else:
        padded = _robust_linear_pad(f, pad_r, pad_c)
        blurred = cv2.GaussianBlur(padded, (0, 0), sigma)
        out = blurred[pad_r:pad_r + rows, pad_c:pad_c + cols]
    if has_nan:
        out[nan_mask] = np.nan
    return out


def regularize_displacement(field: np.ndarray, lam: float) -> np.ndarray:
    """Regularize a displacement field via curvature-penalized least squares (Whittaker-Henderson / Tikhonov).

    Smooths u or v before spatial differentiation. The penalty acts on
    curvature, so slowly varying components are attenuated less than rapidly
    varying components. It does not distinguish measurement noise from real
    localized deformation: increasing ``lam`` can weaken both. A constant
    displacement has zero curvature; even a linear ramp can change near the
    finite-grid boundaries used by the discrete cosine transform (DCT).

    Minimization problem::

        u_hat = argmin_g  sum_p (g_p - f_p)^2  +  lambda * sum ||laplacian(g)||^2

    With uniform weights and Neumann boundaries, this diagonalizes via the
    DCT and has a closed-form solution (O(N log N))::

        u_hat = IDCT( Gamma (.) DCT(f) ),   Gamma = 1 / (1 + lambda*Lambda^2)
        Lambda = Lambda_row[:,None] + Lambda_col[None,:],   Lambda_1d(n)_k = -2 + 2*cos(pi*k/n)

    As lambda increases, high-curvature components are damped more strongly.
    lambda=0 is the identity (zero cost, unchanged behaviour).

    NaNs (IC-GN-rejected points) are temporarily filled via
    :func:`_fill_nan_normalized` before regularizing, and the original NaN
    positions are restored to NaN at the end (NaNs neither spread nor
    disappear, following the same policy as the sigma-smoothing path).

    References (ideas adapted; independent implementation): Whittaker (1922),
    https://doi.org/10.1017/S0013091500077853; Eilers (2003),
    https://doi.org/10.1021/ac034173t. The DCT solution follows the idea of
    Garcia (2010), https://doi.org/10.1016/j.csda.2009.09.020, without its
    missing-value iteration or robust weights.

    Parameters
    ----------
    field : np.ndarray
        2D displacement component (u or v).
    lam : float
        Regularization strength lambda (>=0, 0=disabled). Larger values
        smooth more strongly.

    Returns
    -------
    np.ndarray (float32)
        The regularized field (same shape as the input).
    """
    f = np.asarray(field, dtype=np.float32)
    if lam <= 0 or f.ndim != 2 or f.size <= 9:
        return f
    # scipy.fft is imported lazily (the default lambda=0 path doesn't even
    # need the import, so we stay insensitive to that dependency).
    from scipy.fft import dctn, idctn
    nan_mask = ~np.isfinite(f)
    has_nan = bool(nan_mask.any())
    if has_nan:
        filled = _fill_nan_normalized(f, 1.0)
        if not np.all(np.isfinite(filled)):
            return f
        f = filled
    rows, cols = f.shape
    # A reflective (Neumann) DCT boundary bends a linear ramp at the edge
    # near the ROI edge. Linear extrapolation padding moves this boundary
    # away from the ROI and reduces its effect; it does not guarantee exact
    # ramp preservation because the DCT smoother has global support.
    # The padding width is scaled to Whittaker's effective smoothing length
    # (~lambda^(1/4) cells).
    pad = int(np.clip(np.ceil(4.0 * float(lam) ** 0.25), 4, max(rows, cols)))
    pr = min(pad, rows - 1)
    pc = min(pad, cols - 1)
    if pr >= 1 and pc >= 1:
        fp = _robust_linear_pad(f, pr, pc)   # float32, shape (rows+2pr, cols+2pc)
    else:
        fp = f.astype(np.float64)
        pr = pc = 0
    nr, nc = fp.shape
    # Eigenvalues of the 2nd-difference operator under Neumann boundaries (DCT-II/III).
    lr = -2.0 + 2.0 * np.cos(np.pi * np.arange(nr, dtype=np.float64) / nr)
    lc = -2.0 + 2.0 * np.cos(np.pi * np.arange(nc, dtype=np.float64) / nc)
    lam2 = (lr[:, None] + lc[None, :]) ** 2
    gamma = 1.0 / (1.0 + float(lam) * lam2)
    sm = idctn(gamma * dctn(fp, norm="ortho"), norm="ortho")
    out = sm[pr:pr + rows, pc:pc + cols].astype(np.float32)
    if has_nan:
        out[nan_mask] = np.nan
    return out


# ============================================================
# Input image preprocessing (DIC computation only)
# ============================================================

def preprocess_for_dic(gray: np.ndarray, params: "DICParameters") -> np.ndarray:
    """Input image preprocessing for the DIC computation. **Does not affect the displayed/saved image.**

    Application order: optional static-layer removal (ghost removal) ->
    optional Gaussian denoising -> optional CLAHE (denoising must come first,
    or CLAHE would amplify the noise). Applying the same processing to both the
    reference and current frame keeps matching consistent. When everything is
    disabled (default), the input is returned unchanged (zero cost, unchanged
    behaviour).

    CLAHE only supports uint8/uint16 due to a cv2 constraint. float32 (e.g. an
    averaged reference) is skipped -- since process_frame matches the dtype to
    the reference before calling this function, the apply/skip decision never
    diverges between the reference and current frame.

    The static layer is an additive component of the raw signal, so it is
    subtracted first (blur is linear, so blur(I-delta)=blur(I)-blur(delta)
    stays consistent). The removal map/mask only take effect when present in
    params.extra['static_layer']/['motion_mask']; otherwise (even if the flag
    is True) the static-layer step is a no-op. It is applied symmetrically in
    float to both the reference and current branches.
    """
    out = gray
    # NOTE: Static layer removal (fixed detector contamination). Only active
    # when the estimated delta/mask is present in extra.
    if getattr(params, "preprocess_static_layer", False):
        extra = getattr(params, "extra", None) or {}
        delta = extra.get("static_layer")
        if delta is not None:
            from src.core.static_layer import subtract_static_layer
            out = subtract_static_layer(
                out, delta, extra.get("motion_mask"),
                float(getattr(params, "preprocess_static_layer_strength", 1.0)),
            )
    sigma = float(getattr(params, "preprocess_blur_sigma", 0.0))
    if sigma > 0.0:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    if getattr(params, "preprocess_clahe", False):
        if out.dtype in (np.uint8, np.uint16):
            tile = max(1, int(getattr(params, "preprocess_clahe_tile", 8)))
            # CLAHE: Zuiderveld (1994),
            # https://doi.org/10.1016/b978-0-12-336156-1.50061-6 (computed by OpenCV).
            clahe = cv2.createCLAHE(
                clipLimit=float(getattr(params, "preprocess_clahe_clip", 2.0)),
                tileGridSize=(tile, tile),
            )
            out = clahe.apply(np.ascontiguousarray(out))
        else:
            logger.debug("CLAHE は uint8/uint16 のみ対応。dtype=%s はスキップ", out.dtype)
    return out


# ============================================================
# Strain computation (numeric differentiation of the displacement field) -- shared across the whole pipeline
# ============================================================
# All three paths -- raw DIC (OpenCVBackend.process_frame), post-NMT-
# correction (correction.py), and post-temporal-filter (temporal_filter.py's
# displacement-based consistency mode) -- share these helpers. Equal input
# fields and equal smoothing, spacing, window and measure settings therefore
# use the same strain definition.

def _strain_axis_steps(step: Any) -> Tuple[float, float]:
    """Return positive ``(row_step, column_step)`` spacings."""
    try:
        if np.isscalar(step):
            value = float(step)
            value = value if np.isfinite(value) and value > 0 else 1.0
            return value, value
        values = tuple(step)
        if len(values) != 2:
            raise ValueError
        row_step, column_step = (float(values[0]), float(values[1]))
        row_step = row_step if np.isfinite(row_step) and row_step > 0 else 1.0
        column_step = (column_step if np.isfinite(column_step)
                       and column_step > 0 else 1.0)
        return row_step, column_step
    except (TypeError, ValueError, OverflowError):
        return 1.0, 1.0


def result_reference_grid_spacing(
    result: "DICResult", fallback_step: Any,
) -> Tuple[float, float]:
    """Return actual muDIC grid spacing; preserve local-backend spacing."""
    fallback_row, fallback_column = _strain_axis_steps(fallback_step)
    if not str(getattr(result, "backend", "")).lower().startswith("mudic"):
        return fallback_row, fallback_column

    def _median_positive_spacing(coordinates: np.ndarray, axis: int,
                                 fallback: float) -> float:
        values = np.asarray(coordinates, dtype=np.float64)
        if values.ndim != 2 or values.shape[axis] < 2:
            return fallback
        differences = np.abs(np.diff(values, axis=axis))
        differences = differences[np.isfinite(differences) & (differences > 0)]
        if differences.size == 0:
            return fallback
        spacing = float(np.median(differences))
        return spacing if np.isfinite(spacing) and spacing > 0 else fallback

    row_step = _median_positive_spacing(result.ref_y, 0, fallback_row)
    column_step = _median_positive_spacing(result.ref_x, 1, fallback_column)
    return row_step, column_step


def lsq_plane_gradients(
    f: np.ndarray, step: Any, window: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (df/dy, df/dx) from local ordinary least-squares planes.

    At each grid point fit ``f ~= a0 + a1*xi + a2*eta`` to the finite
    samples in an odd N x N window. xi/eta count column/row steps, so the
    derivatives are a1/column_step and a2/row_step. ``step`` may be a positive
    scalar or a (row_step, column_step) pair in the same units as coordinates.

    For a complete interior window, independent equal-variance displacement
    errors of standard deviation sigma_f give gradient standard deviation
    ``sigma_f / (h*sqrt(N^2*(N^2-1)/12))`` along an axis of spacing h.
    Relative to a two-point central difference, the ratio is
    ``sqrt(24/(N^2*(N^2-1)))``: 0.2 for N=5. This model excludes spatially
    correlated errors, prior smoothing, missing samples and boundaries.
    A larger window also averages genuine variation of the gradient.

    Out-of-field and non-finite samples receive zero weight. At least three
    non-collinear finite samples are required; otherwise both derivatives
    are NaN. A missing center can still have an estimated gradient from its
    neighbors. This is an estimate over that window, not a recovered match.
    Moments use cv2.filter2D correlation and vectorized 3x3 normal equations.

    Idea adapted from pointwise least squares: Pan, Asundi, Xie & Gao (2009),
    https://doi.org/10.1016/j.optlaseng.2008.10.014.
    """
    f64 = np.asarray(f, dtype=np.float64)
    valid = np.isfinite(f64)
    system = _plane_fit_system(valid, window)
    return _plane_fit_gradients(f64, valid, system, step)


def lsq_plane_gradients_pair(
    u: np.ndarray, v: np.ndarray, step: Any, window: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (du/dy, du/dx, dv/dy, dv/dx) of two fields on one grid.

    Equal to ``lsq_plane_gradients(u, ...) + lsq_plane_gradients(v, ...)``
    byte for byte. The weights, normal matrices and solvability depend only
    on which samples are finite; when u and v have the same finite samples
    they are built once and both right-hand sides are still solved
    separately (solving them together changes the rounding).
    """
    u64 = np.asarray(u, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    valid_u = np.isfinite(u64)
    valid_v = np.isfinite(v64)
    system_u = _plane_fit_system(valid_u, window)
    system_v = (system_u if np.array_equal(valid_u, valid_v)
                else _plane_fit_system(valid_v, window))
    du_dy, du_dx = _plane_fit_gradients(u64, valid_u, system_u, step)
    dv_dy, dv_dx = _plane_fit_gradients(v64, valid_v, system_v, step)
    return du_dy, du_dx, dv_dy, dv_dx


def _plane_fit_correlate(img: np.ndarray, kern: np.ndarray) -> np.ndarray:
    # filter2D computes a correlation: dst(y,x) = sum kern[k+dy, k+dx]*img(y+dy, x+dx).
    # BORDER_CONSTANT(0) = out-of-field is weight 0, so the window shrinks automatically at the edges.
    return cv2.filter2D(img, cv2.CV_64F, kern,
                        borderType=cv2.BORDER_CONSTANT)


def _plane_fit_system(valid: np.ndarray, window: int):
    """Window kernels, stacked 3x3 normal matrices and solvability of one mask."""
    rows, cols = valid.shape
    k = int(window) // 2
    dx = np.arange(-k, k + 1, dtype=np.float64)
    kx = np.tile(dx, (2 * k + 1, 1))          # KX[k+η, k+ξ] = ξ
    ky = kx.T                                  # KY[k+η, k+ξ] = η
    ones = np.ones_like(kx)
    w = valid.astype(np.float64)

    s00 = _plane_fit_correlate(w, ones)
    s10 = _plane_fit_correlate(w, kx)
    s01 = _plane_fit_correlate(w, ky)
    s20 = _plane_fit_correlate(w, kx * kx)
    s11 = _plane_fit_correlate(w, kx * ky)
    s02 = _plane_fit_correlate(w, ky * ky)

    # 3x3 normal equations [[s00 s10 s01],[s10 s20 s11],[s01 s11 s02]].a = [b0 b1 b2]
    a_mat = np.empty((rows * cols, 3, 3), dtype=np.float64)
    a_mat[:, 0, 0] = s00.ravel()
    a_mat[:, 0, 1] = s10.ravel()
    a_mat[:, 0, 2] = s01.ravel()
    a_mat[:, 1, 0] = s10.ravel()
    a_mat[:, 1, 1] = s20.ravel()
    a_mat[:, 1, 2] = s11.ravel()
    a_mat[:, 2, 0] = s01.ravel()
    a_mat[:, 2, 1] = s11.ravel()
    a_mat[:, 2, 2] = s02.ravel()

    # Solvability check: at least 3 valid points AND the Gram matrix is
    # non-singular (the moments are sums of 0/1 weights times integer
    # coordinates, so they are integers; for a non-degenerate configuration
    # |det| >= 1 -- 0.5 is used as the float-error margin). For windows up to
    # 63 the closed-form determinant of these integer matrices is exact in
    # float64; with the correlation's small rounding (OpenCV correlates large
    # kernels through a DFT) it stays far closer to the integer than 0.5, so
    # it makes the same decision as the LU determinant used before.
    m00, m01, m02 = s00.ravel(), s10.ravel(), s01.ravel()
    m11, m12, m22 = s20.ravel(), s11.ravel(), s02.ravel()
    det = (m00 * (m11 * m22 - m12 * m12)
           - m01 * (m01 * m22 - m12 * m02)
           + m02 * (m01 * m12 - m11 * m02))
    solvable = (m00 >= 3.0) & (np.abs(det) > 0.5)
    solvable_matrices = a_mat[solvable] if np.any(solvable) else None
    return (ones, kx, ky), solvable, solvable_matrices


def _plane_fit_gradients(f64, valid, system, step):
    """Solve one field's plane fits with a system from ``_plane_fit_system``."""
    (ones, kx, ky), solvable, solvable_matrices = system
    rows, cols = f64.shape
    fz = np.where(valid, f64, 0.0)
    b0 = _plane_fit_correlate(fz, ones)
    b1 = _plane_fit_correlate(fz, kx)
    b2 = _plane_fit_correlate(fz, ky)
    rhs = np.stack([b0.ravel(), b1.ravel(), b2.ravel()], axis=1)

    dfdx = np.full(rows * cols, np.nan, dtype=np.float64)
    dfdy = np.full(rows * cols, np.nan, dtype=np.float64)
    if solvable_matrices is not None:
        # Reshape rhs to (k, 3, 1) to pin down the "matrix x vector" interpretation consistently across both numpy 1.x and 2.x
        sol = np.linalg.solve(solvable_matrices, rhs[solvable][..., None])[..., 0]
        row_step, column_step = _strain_axis_steps(step)
        dfdx[solvable] = sol[:, 1] / column_step
        dfdy[solvable] = sol[:, 2] / row_step
    return dfdy.reshape(rows, cols), dfdx.reshape(rows, cols)


# ============================================================
# Strain measures (finite strain) -- Green-Lagrange / true strain (logarithmic Hencky)
# ============================================================
# The default is "engineering" (small-strain/Cauchy), byte-identical to the
# legacy behaviour. Deformations involving large deformation or rotation
# break small-strain theory (pure rotation theta produces a spurious
# eps_xx=eps_yy=cos(theta)-1), so a finite-strain measure defined in the
# reference configuration can be selected instead. For all three measures,
# (exx,eyy,exy) carry the same meaning as the DICResult fields (exy is
# tensorial shear), so derived properties such as e1/e2/theta_p automatically
# take on the value of whichever measure is selected.
# The definitions are the standard ones: Holzapfel (2000), Nonlinear Solid
# Mechanics: A Continuum Approach for Engineering, Wiley (no DOI).

STRAIN_MEASURE_ENGINEERING = "engineering"
STRAIN_MEASURE_GREEN_LAGRANGE = "green_lagrange"
STRAIN_MEASURE_TRUE = "true"
STRAIN_MEASURES = (
    STRAIN_MEASURE_ENGINEERING,
    STRAIN_MEASURE_GREEN_LAGRANGE,
    STRAIN_MEASURE_TRUE,
)


def params_strain_measure(params: Any) -> str:
    """The strain measure an analysis should compute, read from ``params.extra``.

    The value is stored in ``extra`` to preserve the existing parameter-field
    schema used by projects, presets and optimizer fingerprints. Missing or
    unrecognized values select the historical engineering-strain definition.
    """
    measure = str((getattr(params, "extra", None) or {}).get(
        "strain_measure", STRAIN_MEASURE_ENGINEERING))
    return measure if measure in STRAIN_MEASURES else STRAIN_MEASURE_ENGINEERING

# Threshold on R below which the true-strain eigendecomposition treats the
# deformation as an "isotropic stretch" (principal directions undetermined).
_TRUE_STRAIN_ISO_EPS = 1e-12

# Threshold below which true strain treats F as singular (lambda2 = smallest
# eigenvalue -> 0) and returns NaN.
# The eigenvalue is the squared principal stretch. The 1e-8 threshold thus
# excludes stretches below 1e-4 as a numerical validity guard, not a material
# law or a universal experimental limit.
_TRUE_STRAIN_SINGULAR_EPS = 1e-8


def strain_tensor_from_gradients(
    du_dx: np.ndarray,
    du_dy: np.ndarray,
    dv_dx: np.ndarray,
    dv_dy: np.ndarray,
    measure: str = STRAIN_MEASURE_ENGINEERING,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the symmetric strain tensor (exx, eyy, exy) for the selected **strain measure** from the 4 displacement-gradient components.

    Based on the deformation gradient ``F = I + grad(u)`` and the right
    Cauchy-Green tensor ``C = F^T F``::

        C11 = (1+du_dx)^2 + dv_dx^2
        C22 = du_dy^2 + (1+dv_dy)^2
        C12 = (1+du_dx)*du_dy + dv_dx*(1+dv_dy)

    measure:
      - ``"engineering"``    : Small (engineering/Cauchy) strain
                               eps = 0.5(grad(u)+grad(u)^T).
                               exx=du_dx, eyy=dv_dy, exy=0.5(du_dy+dv_dx).
                               **Byte-identical to the legacy
                               strain_fields_from_displacement.**
      - ``"green_lagrange"`` : Green-Lagrange strain E = 0.5(C - I).
                               Exx=0.5(C11-1), Eyy=0.5(C22-1), Exy=0.5*C12.
      - ``"true"``           : Material (Lagrangian) logarithmic strain
                               (Hencky) E = 0.5*ln(C). Eigendecomposes the
                               symmetric 2x2 C and reconstructs
                               0.5*ln(eigenvalue) along the principal
                               directions.

    Both finite measures are **invariant under rigid rotation** (for
    F=R*U, C=U^2, independent of R). Returning 0 under pure rotation is the
    essential difference from small strain.

    Inputs work with numpy broadcasting whether they are scalars or 2D
    arrays. NaN inputs pass through as NaN.
    """
    if measure == STRAIN_MEASURE_ENGINEERING:
        # Return the legacy formula as-is (byte-compatible, including dtype).
        return du_dx, dv_dy, 0.5 * (du_dy + dv_dx)

    a = np.asarray(du_dx, dtype=np.float64)
    b = np.asarray(du_dy, dtype=np.float64)
    c = np.asarray(dv_dx, dtype=np.float64)
    d = np.asarray(dv_dy, dtype=np.float64)

    # Right Cauchy-Green tensor C = F^T F (F = I + grad(u)).
    C11 = (1.0 + a) ** 2 + c ** 2
    C22 = b ** 2 + (1.0 + d) ** 2
    C12 = (1.0 + a) * b + c * (1.0 + d)

    if measure == STRAIN_MEASURE_GREEN_LAGRANGE:
        return 0.5 * (C11 - 1.0), 0.5 * (C22 - 1.0), 0.5 * C12

    if measure == STRAIN_MEASURE_TRUE:
        # Material (Lagrangian) logarithmic (Hencky) strain E = 0.5*ln(C).
        # Eigenvalues of the symmetric 2x2 C=[[C11,C12],[C12,C22]] are
        # lambda1,2 = mean +/- R, and the principal directions are
        # cos2*phi=(C11-C22)/(2R), sin2*phi=C12/R. E's eigenvalues are
        # 0.5*ln(lambda).
        mean = 0.5 * (C11 + C22)
        half_diff = 0.5 * (C11 - C22)
        R = np.sqrt(half_diff ** 2 + C12 ** 2)
        # Reject a nearly singular metric rather than hiding it behind the
        # logarithm's clipping floor. This test concerns squared stretches;
        # C alone does not distinguish an orientation-reversing map.
        degenerate = (mean - R) < _TRUE_STRAIN_SINGULAR_EPS
        with np.errstate(invalid="ignore", divide="ignore"):
            lam1 = np.clip(mean + R, 1e-12, None)
            lam2 = np.clip(mean - R, 1e-12, None)
            e1 = 0.5 * np.log(lam1)   # 0.5*ln(lambda1) = E's maximum eigenvalue
            e2 = 0.5 * np.log(lam2)   # 0.5*ln(lambda2) = E's minimum eigenvalue
            e_sum = 0.5 * (e1 + e2)
            e_dif = 0.5 * (e1 - e2)
            cos2 = half_diff / R
            sin2 = C12 / R
            exx_f = e_sum + e_dif * cos2
            eyy_f = e_sum - e_dif * cos2
            exy_f = e_dif * sin2
        # R -> 0 (isotropic stretch, principal direction undetermined): use
        # the isotropic value e1(=e2) with shear 0.
        # Both branches are computed first, then selected via where, to cut
        # off 0/0 NaN propagation.
        iso = R <= _TRUE_STRAIN_ISO_EPS
        exx_f = np.where(iso, e1, exx_f)
        eyy_f = np.where(iso, e2, eyy_f)
        exy_f = np.where(iso, 0.0, exy_f)
        exx_f = np.where(degenerate, np.nan, exx_f)
        eyy_f = np.where(degenerate, np.nan, eyy_f)
        exy_f = np.where(degenerate, np.nan, exy_f)
        return exx_f, eyy_f, exy_f

    raise ValueError(tr("未知のひずみ測度: {measure}").format(measure=measure))


def _displacement_gradients(
    u: np.ndarray,
    v: np.ndarray,
    step: Any,
    displacement_smoothing_sigma: float = 0.0,
    strain_window: int = 1,
    disp_reg_lambda: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared preprocessing that returns the 4 gradients (du_dx, du_dy, dv_dx, dv_dy) of the displacement field (u, v).

    Runs smoothing -> regularization -> numeric differentiation (window fit or
    np.gradient) in one place, so that engineering strain and finite strain
    use **identical gradients** and cannot drift apart.
    """
    sigma = float(displacement_smoothing_sigma)
    u_s = smooth_field_preserve_gradient(np.asarray(u, dtype=np.float32), sigma)
    v_s = smooth_field_preserve_gradient(np.asarray(v, dtype=np.float32), sigma)
    reg = float(disp_reg_lambda)
    if reg > 0:
        u_s = regularize_displacement(u_s, reg)
        v_s = regularize_displacement(v_s, reg)
    row_step, column_step = _strain_axis_steps(step)
    if (int(strain_window) >= 3 and u_s.ndim == 2 and u_s.size >= 9
            and u_s.shape[0] >= 2 and u_s.shape[1] >= 2):
        axis_steps = (row_step, column_step)
        du_dy, du_dx, dv_dy, dv_dx = lsq_plane_gradients_pair(
            u_s, v_s, axis_steps, int(strain_window))
    else:
        # A valid, narrow ROI can produce a 1xN or Nx1 subset grid.  Preserve
        # derivatives along sampled axes and mark unobservable ones as NaN.
        def axis_gradient(field: np.ndarray, axis: int, spacing: float) -> np.ndarray:
            if field.ndim <= axis or field.shape[axis] < 2:
                return np.full(field.shape, np.nan, dtype=np.float32)
            return np.asarray(np.gradient(field, spacing, axis=axis))

        du_dy = axis_gradient(u_s, 0, row_step)
        du_dx = axis_gradient(u_s, 1, column_step)
        dv_dy = axis_gradient(v_s, 0, row_step)
        dv_dx = axis_gradient(v_s, 1, column_step)
    return du_dx, du_dy, dv_dx, dv_dy


def inplane_jacobian_from_gradients(
    du_dx: np.ndarray, du_dy: np.ndarray,
    dv_dx: np.ndarray, dv_dy: np.ndarray,
) -> np.ndarray:
    """Return ``det(I + grad(u))`` from all four in-plane gradients."""
    return ((1.0 + np.asarray(du_dx)) * (1.0 + np.asarray(dv_dy))
            - np.asarray(du_dy) * np.asarray(dv_dx))


def _physical_displacement_gradients(
    u: np.ndarray,
    v: np.ndarray,
    reference_x: np.ndarray,
    reference_y: np.ndarray,
    displacement_smoothing_sigma: float,
    strain_window: int,
    disp_reg_lambda: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Differentiate muDIC samples in their actual reference coordinates.

    Uniform B-spline parameters do not imply uniform pixel spacing. Fit and
    retain the physical affine part in float64, smooth/regularize only its
    residual, then fit residual gradients using actual X/Y coordinates.
    This preserves uniform physical stretch, shear and rotation at edges too.
    Sigma, window and regularization still act on sample-index neighborhoods;
    they do not describe a spatially uniform physical smoothing width.
    Displacement values and their missing mask are never changed here.
    """
    u64, v64, x64, y64 = (
        np.asarray(a, dtype=np.float64)
        for a in (u, v, reference_x, reference_y)
    )
    missing = np.full(u64.shape, np.nan, dtype=np.float64)
    valid = (np.isfinite(u64) & np.isfinite(v64)
             & np.isfinite(x64) & np.isfinite(y64))
    if u64.ndim != 2 or np.count_nonzero(valid) < 3:
        return tuple(missing.copy() for _ in range(4))
    # Center before scaling: large absolute coordinates must not hide small
    # local spacing in the float32 residual filters.
    x_origin, y_origin = np.mean(x64[valid]), np.mean(y64[valid])
    x_scale, y_scale = np.ptp(x64[valid]), np.ptp(y64[valid])
    if x_scale <= 0.0 or y_scale <= 0.0:
        return tuple(missing.copy() for _ in range(4))
    x, y = (x64 - x_origin) / x_scale, (y64 - y_origin) / y_scale
    design = np.column_stack([np.ones(np.count_nonzero(valid)), x[valid], y[valid]])
    coefficients, _, rank, _ = np.linalg.lstsq(
        design, np.column_stack([u64[valid], v64[valid]]), rcond=None,
    )
    if rank < 3:
        return tuple(missing.copy() for _ in range(4))
    residuals = []
    for component, field in enumerate((u64, v64)):
        affine = (coefficients[0, component] + coefficients[1, component] * x
                  + coefficients[2, component] * y)
        residual = np.where(valid, field - affine, np.nan)
        residual = smooth_field_preserve_gradient(residual, float(displacement_smoothing_sigma))
        if float(disp_reg_lambda) > 0.0:
            residual = regularize_displacement(residual, float(disp_reg_lambda))
        residuals.append(np.asarray(residual, dtype=np.float64))

    def residual_gradient(field):
        if (int(strain_window) >= 3 and field.size >= 9
                and min(field.shape) >= 2):
            # Centered covariance solves the local plane stably. Coordinates
            # were also scaled above to accommodate anisotropic spacing.
            usable = valid & np.isfinite(field)
            kernel = np.ones((int(strain_window), int(strain_window)), dtype=np.float64)

            def total(values):
                return cv2.filter2D(
                    np.where(usable, values, 0.0).astype(np.float64),
                    cv2.CV_64F, kernel, borderType=cv2.BORDER_CONSTANT,
                )

            count = total(np.ones(field.shape))
            denominator = np.maximum(count, 1.0)
            sx, sy, sf = total(x), total(y), total(field)
            xx = total(x * x) - sx * sx / denominator
            yy = total(y * y) - sy * sy / denominator
            xy = total(x * y) - sx * sy / denominator
            xf = total(x * field) - sx * sf / denominator
            yf = total(y * field) - sy * sf / denominator
            determinant = xx * yy - xy * xy
            solvable = ((count >= 3.0) & (xx > 0.0) & (yy > 0.0)
                        & np.isfinite(determinant)
                        & (determinant > 1.0e-10 * xx * yy))
            dx, dy = missing.copy(), missing.copy()
            np.divide(xf * yy - yf * xy, determinant, out=dx, where=solvable)
            np.divide(yf * xx - xf * xy, determinant, out=dy, where=solvable)
            return dx / x_scale, dy / y_scale

        if min(field.shape) < 2:
            return missing.copy(), missing.copy()
        x_axis, y_axis = np.nanmedian(x, axis=0), np.nanmedian(y, axis=1)
        dx_axis, dy_axis = np.diff(x_axis), np.diff(y_axis)
        rectilinear = (
            np.all(np.isfinite(x_axis)) and np.all(np.isfinite(y_axis))
            and (np.all(dx_axis > 0.0) or np.all(dx_axis < 0.0))
            and (np.all(dy_axis > 0.0) or np.all(dy_axis < 0.0))
            and np.allclose(x, x_axis[None, :], rtol=1.e-10, atol=1.e-10)
            and np.allclose(y, y_axis[:, None], rtol=1.e-10, atol=1.e-10)
        )
        if rectilinear:
            # Nonuniform finite-difference weights preserve the accuracy of
            # the window-off path; dividing an index secant by its spacing
            # would bias even a quadratic physical displacement field.
            dy, dx = np.gradient(field, y_axis, x_axis)
            return dx / x_scale, dy / y_scale
        # With the fitting window disabled, retain finite differences. The
        # coordinate Jacobian also supports a nonrectilinear reference grid.
        fr, fc = np.gradient(field)
        xr, xc = np.gradient(x)
        yr, yc = np.gradient(y)
        determinant = xc * yr - xr * yc
        scale = np.hypot(xc, yc) * np.hypot(xr, yr)
        solvable = (np.isfinite(determinant) & (scale > 0.0)
                    & (np.abs(determinant) > 1.0e-10 * scale))
        dx, dy = missing.copy(), missing.copy()
        np.divide(fc * yr - fr * yc, determinant, out=dx, where=solvable)
        np.divide(fr * xc - fc * xr, determinant, out=dy, where=solvable)
        return dx / x_scale, dy / y_scale

    du_dx, du_dy = residual_gradient(residuals[0])
    dv_dx, dv_dy = residual_gradient(residuals[1])
    return (du_dx + coefficients[1, 0] / x_scale,
            du_dy + coefficients[2, 0] / y_scale,
            dv_dx + coefficients[1, 1] / x_scale,
            dv_dy + coefficients[2, 1] / y_scale)


def strain_fields_and_jacobian_from_displacement(
    u: np.ndarray,
    v: np.ndarray,
    step: Any,
    displacement_smoothing_sigma: float = 0.0,
    strain_window: int = 1,
    disp_reg_lambda: float = 0.0,
    measure: str = STRAIN_MEASURE_ENGINEERING,
    reference_x: Optional[np.ndarray] = None,
    reference_y: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strain and Jacobian, optionally on muDIC's physical grid."""
    if reference_x is not None and reference_y is not None:
        gradients = _physical_displacement_gradients(
            u, v, reference_x, reference_y,
            displacement_smoothing_sigma, strain_window, disp_reg_lambda,
        )
    else:
        gradients = _displacement_gradients(
            u, v, step,
            displacement_smoothing_sigma=displacement_smoothing_sigma,
            strain_window=strain_window,
            disp_reg_lambda=disp_reg_lambda,
        )
    exx, eyy, exy = strain_tensor_from_gradients(*gradients, measure)
    return exx, eyy, exy, inplane_jacobian_from_gradients(*gradients)


def strain_fields_from_displacement(
    u: np.ndarray,
    v: np.ndarray,
    step: Any,
    displacement_smoothing_sigma: float = 0.0,
    strain_window: int = 1,
    disp_reg_lambda: float = 0.0,
    measure: str = STRAIN_MEASURE_ENGINEERING,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared routine that computes strain (exx, eyy, exy) for the selected measure from the displacement field (u, v).

    1. If ``displacement_smoothing_sigma > 0``, smooth the displacement via
       :func:`smooth_field_preserve_gradient` (as before).
    2. If ``disp_reg_lambda > 0``, smooth the displacement via
       :func:`regularize_displacement` (curvature-penalty regularization) to
       suppress sub-resolution wobble before differentiation. lambda=0
       disables it -- unchanged behaviour.
    3. Differentiate via :func:`lsq_plane_gradients` (window fit) if
       ``strain_window >= 3``, otherwise via ``np.gradient`` (legacy,
       default).
    4. Obtain the symmetric strain for the selected measure from the 4
       gradients via :func:`strain_tensor_from_gradients`.

    The raw / post-correction / post-filter paths share this function,
    preventing drift in the strain definition. The ``measure`` default
    "engineering" is **byte-identical** to the legacy engineering strain
    (existing callers are unaffected).
    """
    exx, eyy, exy, _jacobian = strain_fields_and_jacobian_from_displacement(
        u, v, step,
        displacement_smoothing_sigma=displacement_smoothing_sigma,
        strain_window=strain_window,
        disp_reg_lambda=disp_reg_lambda,
        measure=measure,
    )
    return exx, eyy, exy


def recompute_result_strain_measure(
    result: "DICResult",
    measure: str,
    step: float,
    displacement_smoothing_sigma: float = 0.0,
    strain_window: int = 1,
    disp_reg_lambda: float = 0.0,
    source_measure: str = STRAIN_MEASURE_ENGINEERING,
    force_recompute: bool = False,
) -> "DICResult":
    """Recompute strain and its in-plane Jacobian from the stored strain source.

    A changed result preserves displacement, correlation, grid and provenance.
    Stored analytical gradients are retained when they supplied the strain;
    otherwise the selected grid-differentiation settings are applied to u/v.

    When the requested and stored measures match, the original result is
    returned unchanged unless ``force_recompute`` is true.  The forced path is
    used when post-analysis differentiation settings (smoothing, fitting
    window, or regularization) changed without changing the measure.  This
    shared function lets already-analysed projects be displayed consistently
    from their saved displacement fields.  The returned exx/eyy/exy have shape
    ``(rows, cols)``, compatible with the npz format.
    """
    # ``source_measure`` is the measure that ``result.exx/eyy/exy`` already
    # hold.  It defaults to engineering because results analysed before the
    # measure became selectable hold engineering strain; for them, a request
    # for engineering strain returns the same object with no computation.
    if measure is None or (measure == source_measure and not force_recompute):
        return result
    affine = (result.affine_dudx, result.affine_dudy,
              result.affine_dvdx, result.affine_dvdy)
    is_mudic = str(getattr(result, "backend", "")).lower().startswith("mudic")
    mudic_postprocess = is_mudic and (
        float(displacement_smoothing_sigma) > 0.0
        or int(strain_window) >= 3 or float(disp_reg_lambda) > 0.0)
    use_affine = (getattr(result, "strain_from_affine", False)
                  and all(a is not None for a in affine)
                  and not mudic_postprocess)
    if use_affine:
        # The stored strain came from the IC-GN affine (per-subset) gradients
        # (strain_source="icgn_affine").  Re-derive the requested measure from
        # the SAME gradients, exactly as the analysis did (see the use_p_strain
        # branch in OpenCVBackend), so switching the display measure only changes
        # the measure formula -- it must not silently fall back to grid
        # differentiation, which would change the strain source and the gauge
        # length and give different numbers.  (When the affine arrays are only
        # carried as metadata -- strain_from_affine False -- the strain came
        # from the grid, so we keep converting from u,v below.)
        exx, eyy, exy = strain_tensor_from_gradients(*affine, measure)
        jacobian = inplane_jacobian_from_gradients(*affine)
    else:
        u = result.displacements[..., 0]
        v = result.displacements[..., 1]
        step = result_reference_grid_spacing(result, step)
        exx, eyy, exy, jacobian = strain_fields_and_jacobian_from_displacement(
            u, v, step,
            displacement_smoothing_sigma=displacement_smoothing_sigma,
            strain_window=strain_window,
            disp_reg_lambda=disp_reg_lambda,
            measure=measure,
            reference_x=(result.ref_x if is_mudic else None),
            reference_y=(result.ref_y if is_mudic else None),
        )
    return DICResult(
        displacements=result.displacements,
        correlation=result.correlation,
        exx=exx, eyy=eyy, exy=exy,
        grid_x=result.grid_x,
        grid_y=result.grid_y,
        backend=result.backend,
        # A strain-measure conversion replaces only strain and its Jacobian;
        # all other data, including the IC-GN affine gradients, is carried over.
        affine_dudx=result.affine_dudx,
        affine_dudy=result.affine_dudy,
        affine_dvdx=result.affine_dvdx,
        affine_dvdy=result.affine_dvdy,
        strain_from_affine=use_affine,
        inplane_jacobian=jacobian,
        progressive_diagnostics=getattr(result, "progressive_diagnostics", None),
        progressive_subset_size=getattr(
            result, "progressive_subset_size", None
        ),
        rematch_evidence=getattr(result, "rematch_evidence", None),
        correction_source=getattr(result, "correction_source", None),
    )


# ============================================================
# Abstract backend
# ============================================================

class DICBackend(ABC):
    @abstractmethod
    def set_reference(
        self,
        image: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> None: ...

    @abstractmethod
    def process_frame(self, image: np.ndarray) -> DICResult: ...

    @property
    @abstractmethod
    def name(self) -> str: ...


ZNCCMatchTuple = Tuple[int, float, float, float, float, float]


class ZNCCMatchProvider(Protocol):
    """Explicit provider for a complete fixed-reference ZNCC point batch.

    The provider owns any external runtime.  It must return exactly one tuple
    for every supplied subset centre, in centre-index order.  Because the
    tuples have the same format as the ``_tplmatch_one`` result, an
    out-of-process GPU implementation can plug in without importing its CUDA
    stack into the product process.

    A provider may additionally offer ``match_rows(current_image, *,
    subpixel_method)`` returning the same rows as one ``(N, 6)`` float64
    array ``[index, u, v, center_x, center_y, correlation]`` in centre-index
    order.  The engine prefers that array hand-off and stores it with NumPy;
    the stored values are bit-identical to iterating the tuples.

    A provider that declares ``supports_icgn = True`` may be used with
    ``subpixel_method="icgn"`` (fixed reference, ``icgn_fallback="nan"``).
    Its ``match_rows`` then returns ``(N, 12)`` rows ``[index, u, v,
    center_x, center_y, zncc, du_dx, du_dy, dv_dx, dv_dy, status,
    iterations]``: accepted rows (status 0 or 1) are finite, rejected rows
    are NaN in columns 1..9, and status 9 marks an integer peak on the
    configured search boundary.  The engine stores them exactly as the CPU
    IC-GN path does (float64 difference rounded to float32, correlation 0 for
    rejected points, affine gradients for ``strain_source="icgn_affine"``).
    With ``subpixel_method="icgn"`` the engine raises the invalid-format
    error for a result of any other width and for a provider without
    ``match_rows``.
    """

    def initialize(
        self,
        reference_image: np.ndarray,
        subset_centers: np.ndarray,
        params: DICParameters,
    ) -> None: ...

    def match(
        self,
        current_image: np.ndarray,
        *,
        subpixel_method: str,
    ) -> Iterable[ZNCCMatchTuple]: ...

    def close(self) -> None: ...


# ============================================================
# OpenCV backend (local-subset DIC)
# ============================================================

def _neighbour_median_steps(steps, grid_shape):
    """Median one-frame step of each grid point's existing neighbours.

    The point itself is excluded, so a run of bad points along the grid edge
    cannot vouch for its own members. Points with fewer than
    ``_MIN_TRACKING_NEIGHBOURS`` finite neighbours return NaN: they have no
    usable support and are not judged.
    """
    rows, cols = grid_shape
    field = np.asarray(steps, dtype=np.float64).reshape(rows, cols, 2)
    padded = np.pad(field, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    stack = np.stack([
        padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
        for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc
    ])
    support = np.isfinite(stack).all(axis=-1).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        medians = np.nanmedian(stack, axis=0)
    medians[support < _MIN_TRACKING_NEIGHBOURS] = np.nan
    return medians.reshape(-1, 2)


def _match_adaptive_point(i, context):
    """Evaluate one point without advancing parent-owned reference state."""
    sr = context["sr"]
    H = context["H"]
    W = context["W"]
    curr = context["curr"]
    half = context["half"]
    ss = context["ss"]
    centres = context["centres"]
    template_offset = context["template_offset"]
    spm = context["spm"]
    use_icgn = context["use_icgn"]
    ic_interp = context["ic_interp"]
    curr_f32 = context["curr_f32"]
    ic_max = context["ic_max"]
    ic_tol = context["ic_tol"]
    ic_reject = context["ic_reject"]
    a_tmpl = context["a_tmpl"]
    a_ring = context["a_ring"]
    a_precomp = context["a_precomp"]
    a_peak_self = context["a_peak_self"]
    lost = context["lost"]

    if lost[i]:
        return (i, None)
    sx = int(round(centres[i, 0])); sy = int(round(centres[i, 1]))
    sy0 = max(0, sy - half - sr); sy1 = min(H, sy + half + sr + 1)
    sx0 = max(0, sx - half - sr); sx1 = min(W, sx + half + sr + 1)
    patch = curr[sy0:sy1, sx0:sx1]
    tmpl = a_tmpl[i]
    if patch.shape[0] < ss or patch.shape[1] < ss:
        return (i, None)
    res = cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)
    _, zncc, _, mloc = cv2.minMaxLoc(res)
    boundary_peak = OpenCVBackend._peak_on_response_boundary(
        res,
        mloc,
        image_clipped_left=(sx - half - sr < 0),
        image_clipped_right=(sx + half + sr + 1 > W),
        image_clipped_top=(sy - half - sr < 0),
        image_clipped_bottom=(sy + half + sr + 1 > H),
    )
    if boundary_peak and not use_icgn:
        return (i, None)
    if use_icgn:
        # NOTE: Reuses the precomputation as long as template i hasn't
        # changed (lazy computation). Since only one job touches each
        # i per frame, there is no thread contention.
        precomp = a_precomp[i] if a_precomp is not None else None
        if precomp is None:
            ring, edges = a_ring[i]
            precomp = OpenCVBackend._icgn_precompute(
                tmpl, ring, edges, *_shape_args(context.get("ic_shape", ICGN_SHAPE_AFFINE)))
            if a_precomp is not None:
                a_precomp[i] = precomp
        ox, oy = template_offset[i]
        # The tracked/predicted position is the material point, whereas IC-GN
        # maps the integer-cut template centre. Remove its subpixel
        # anchor for this seed; refinement estimates the new affine
        # map and applies that anchor again below.
        previous_seed = (
            float(centres[i, 0] - ox), float(centres[i, 1] - oy))
        seeds = [previous_seed]
        if not boundary_peak:
            integer_seed = (
                float(sx0 + mloc[0] + half),
                float(sy0 + mloc[1] + half))
            if integer_seed != previous_seed:
                seeds.append(integer_seed)
        best = None
        quad = [] if _precomp_is_quadratic(precomp) else None
        for seed_index, (x0, y0) in enumerate(seeds):
            start = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            u, v, ux, uy, vx, vy, zncc_i, conv = OpenCVBackend._icgn_refine(
                precomp, curr_f32, x0, y0,
                start,
                ic_max, ic_tol, ic_interp, **_quad_kw(quad))
            if seed_index > 0:
                # The integer peak is matched in this image; the tracked
                # position (the first seed) is a prediction whose limit is
                # the response-window test below.
                conv = conv and not _icgn_moved_from_start(u, v, start)
            if not (conv and math.isfinite(zncc_i)
                    and zncc_i >= ic_reject
                    and all(math.isfinite(q) for q in (u, v, ux, uy, vx, vy))):
                continue
            cx, cy = x0 + u, y0 + v
            rx = int(round(cx - sx0 - half))
            ry = int(round(cy - sy0 - half))
            if not (0 <= rx < res.shape[1] and 0 <= ry < res.shape[0]):
                continue
            if OpenCVBackend._peak_on_response_boundary(
                res, (rx, ry),
                image_clipped_left=(sx - half - sr < 0),
                image_clipped_right=(sx + half + sr + 1 > W),
                image_clipped_top=(sy - half - sr < 0),
                image_clipped_bottom=(sy + half + sr + 1 > H),
            ):
                continue
            mapped_x = cx + (1.0 + ux) * ox + uy * oy
            mapped_y = cy + vx * ox + (1.0 + vy) * oy
            if quad:
                # The quadratic warp also bends the material point's offset.
                uxx, uxy, uyy, vxx, vxy, vyy = quad
                mapped_x += 0.5 * uxx * ox * ox + uxy * ox * oy + 0.5 * uyy * oy * oy
                mapped_y += 0.5 * vxx * ox * ox + vxy * ox * oy + 0.5 * vyy * oy * oy
            candidate = (
                mapped_x,
                mapped_y,
                float(zncc_i), float(res[ry, rx]))
            # Both candidates use the same refined ZNCC criterion.
            # Retain the tracked candidate on an exact tie; a nearby
            # seed is not forced when a distant match is better.
            if best is None or candidate[2] > best[2]:
                best = candidate
        return (i, best)
    mx, my = mloc
    if a_peak_self is not None:
        # The reference correction supplies both axes, including its
        # own edge handling. Do not calculate offsets it replaces.
        dxs, dys = OpenCVBackend._reference_corrected_offset(
            tmpl, curr, sx0 + mx + half, sy0 + my + half,
            spm, a_peak_self[i])
    else:
        dxs, dys = OpenCVBackend._subpixel_offset(res, mx, my, spm)
        rh, rw = res.shape
        if mx == 0 and sx - half - sr < 0 and rw >= 2:
            dxs = OpenCVBackend._image_edge_axis_offset(
                curr, tmpl, sx0 + mx, sy0 + my, 0, -1, spm)
        elif mx == rw - 1 and sx + half + sr + 1 > W and rw >= 2:
            dxs = OpenCVBackend._image_edge_axis_offset(
                curr, tmpl, sx0 + mx, sy0 + my, 0, 1, spm)
        if my == 0 and sy - half - sr < 0 and rh >= 2:
            dys = OpenCVBackend._image_edge_axis_offset(
                curr, tmpl, sx0 + mx, sy0 + my, 1, -1, spm)
        elif my == rh - 1 and sy + half + sr + 1 > H and rh >= 2:
            dys = OpenCVBackend._image_edge_axis_offset(
                curr, tmpl, sx0 + mx, sy0 + my, 1, 1, spm)
    mcx = sx0 + (mloc[0] + dxs) + half
    mcy = sy0 + (mloc[1] + dys) + half
    ox, oy = template_offset[i]
    return (i, (mcx + ox, mcy + oy, float(zncc), float(zncc)))


def _match_sequential_point(i, context):
    """Keep the ordinary sequential/GMC template and subpixel-anchor rules."""
    template = context["template_centres"]
    search = context["search_centres"]
    return OpenCVBackend._tplmatch_one(
        i,
        float(template[i, 0]), float(template[i, 1]),
        float(search[i, 0]), float(search[i, 1]),
        context["ref_arr"], context["curr"], context["half"], context["ss"],
        context["sr"], context["H"], context["W"], context["spm"],
        context["curr_f32"], context["icgn"], None,
        correct_reference_bias=True,
    )


# How a carry-over row was obtained (element 10 of a _match_carryover_point row; a quadratic row appends six second derivatives after it).
CARRY_FAILED = 0          # no solution of its own; a point solved from its neighbours (retry or neighbour check) keeps this kind
CARRY_FROM_START = 1      # IC-GN accepted from the carried/neighbour start
CARRY_FROM_SEARCH = 2     # IC-GN accepted after the integer search
CARRY_PEAK_FIT = 3        # parabola/Gaussian peak fit (no IC-GN)
CARRY_FALLBACK_FIT = 4    # IC-GN rejected; icgn_fallback="parabola" peak fit
# With progressive subset reduction (on the CPU, and in the rows of a provider's
# match_progressive_carryover):
CARRY_FROM_PROGRESSIVE = 5          # the progressive chain, refined by IC-GN or peak fit
CARRY_PROGRESSIVE_FALLBACK_FIT = 6  # chain IC-GN rejected; icgn_fallback="parabola" keeps the chain's value
# A provider's chain record has one int32 row per point (the GPU worker's
# stateful_protocol.CHAIN_COLUMNS): chain ran, selected subset size (0 when the
# first stage failed), target reached, the code of the stage failure that
# stopped the chain short of the target, boundary expansions, and IC-GN flags.
# The codes name the failed checks of progressive_dic.match_seeded_subset.
_CHAIN_STOP_REASONS = {
    1: "full_search_domain_outside_image",
    2: "reference_subset_is_flat",
    3: "local_search_exceeds_capture_bounds",
    4: "best_peak_on_search_boundary",
    5: "nonfinite_subpixel_peak",
    6: "subpixel_peak_exceeds_capture_bounds",
}
_CHAIN_ICGN_ATTEMPTED = 1   # _ChainOutcome.icgn_attempted
_CHAIN_ICGN_ACCEPTED = 2    # _ChainOutcome.icgn_accepted
_CHAIN_RETAINED = 4         # _ChainOutcome.retained
# Rejected and missing: the neighbour-seeded retry may solve the point (its
# target template is not degenerate), whatever the rejected refinement's status.
_CHAIN_RETRYABLE = 8
# A carried start whose ZNCC falls this far below the point's expected score
# (the higher of its own previous score and its fresh neighbours' median) is
# also searched, and the better-correlated solution is kept. When a local
# deformation appeared within one image (a synthetic sequence, subset 17), the
# start held 7 points at a false solution with ZNCC 0.64-0.86 while their
# neighbours stayed at 0.997, and the false solutions were carried on.
CARRY_RESEARCH_DROP = 0.05
# An IC-GN solution farther than this (px, either axis) from the median of the
# positions its accepted 8-neighbours predict through their displacement
# gradients is solved again from that prediction, and the higher ZNCC is kept.
# Smooth deformation moves a grid neighbour's prediction by about 0.2 px at
# most in the synthetic sequences (curvature of the local deformations, step
# 4 px). With subset 9, in one sequence a few points per image settled 1.7-4.8
# px off at ZNCC 0.95-0.97 next to neighbours at 0.996: below
# CARRY_RESEARCH_DROP and below the jump limit, so the false solution was
# carried on.
CARRY_NEIGHBOUR_DEV = 1.0
# Trust review of the combined path (progressive matching with carry-over and
# IC-GN; _carryover_trust_review, last of the reviews). A solution is trusted
# when its ZNCC is at least the median ZNCC of the image's accepted solutions
# minus CARRY_TRUST_MARGIN. A solution that does not continue the point's own
# previous solution (no fresh start, or a step from it that differs from the
# anchored neighbours' median step by more than CARRY_TRUST_HOP px on either
# axis) is kept only when at least _MIN_TRACKING_NEIGHBOURS anchored, trusted
# and continuing 8-neighbours predict it and the median of their predictions
# lies within CARRY_TRUST_CONFIRM px of it on both axes; otherwise it is
# withdrawn. In an image without anchors (the first analysed image, or after
# every anchor was lost) a solution is withdrawn only when the median
# prediction of at least _MIN_TRACKING_NEIGHBOURS trusted neighbours lies
# farther than CARRY_TRUST_CONFIRM px on either axis. Reason: on a weakly
# textured band, a subset template can find several near-equal peaks a few
# px apart. In the experimental image sequence used to set the values, such
# grid points hopped by 2-70 px per image at ZNCC 0.54-0.90 while the
# textured specimen held 0.97-0.99. The three neighbour-based reviews compare
# a point with its 8-neighbours, which lay on the same band, so the band
# points confirmed one another's hops and the drifting values entered the
# strain of the specimen's top grid row. The values were chosen on 30 images
# of that sequence. On 21 synthetic sequences with known displacements, not
# used to choose them, the error measure (RMSE of the valid points' error
# plus 2 x (1 - valid fraction), px) fell in 15 sequences and rose in none.
CARRY_TRUST_MARGIN = 0.1
CARRY_TRUST_HOP = 2.0
CARRY_TRUST_CONFIRM = 2.0
# Statuses of an unsolved GPU carry-over point that the neighbour-seeded retry
# must skip, as the CPU path does: template outside the image (2), degenerate
# template (3), no search response inside the image (4) and an integer peak on
# the configured search boundary (9).
_CARRY_GPU_FINAL_STATUSES = frozenset((2, 3, 4, 9))


class _PointInvariants:
    """Fixed-reference IC-GN invariants of single points, kept once computed.

    The GPU carry-over path solves only the few points its review withdraws
    or questions on the CPU; their invariants need not exist for all points.
    """

    def __init__(self, ref, poi0, half, ss, shape=ICGN_SHAPE_AFFINE):
        self._ref, self._poi0, self._half, self._ss = ref, poi0, half, ss
        self._shape = shape
        self._cache = {}

    def __getitem__(self, i):
        i = int(i)
        if i not in self._cache:
            tx = int(round(float(self._poi0[i, 0])))
            ty = int(round(float(self._poi0[i, 1])))
            self._cache[i] = OpenCVBackend._icgn_precompute_at(
                self._ref, tx, ty, self._ss, *_shape_args(self._shape))
        return self._cache[i]


# The GPU carry-over review solves a call with at least this many points in
# the review processes (carryover_review.CarryoverReviewPool) once they are
# ready; a smaller call, or one before they are ready, is solved here. Both
# run _icgn_seed_retry_one on the same inputs and give the same results.
CARRY_REVIEW_PROCESS_MIN_JOBS = 4


def _nanmedian_axis0(a):
    """``np.nanmedian(a, axis=0)`` of a float64 stack, with NumPy's selection and arithmetic.

    For a first axis shorter than 600, NumPy masks the NaNs, orders each slice
    by ``argsort`` of the data with NaN replaced by +inf, takes the entries at
    positions (c - 1) // 2 and c // 2 of the ordered slice, where c counts the
    entries that are not NaN (a masked entry there counts as +inf), and returns
    their sum divided by 2; a slice without such entries is NaN. This repeats
    exactly those steps without masked arrays, so every bit is the same,
    including the sign of a zero median and infinite values; other inputs use
    NumPy.
    """
    a = np.asarray(a)
    if (a.dtype != np.float64 or a.ndim < 2 or not 0 < a.shape[0] < 600
            or a.size == 0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return np.nanmedian(a, axis=0)
    missing = np.isnan(a)
    filled = np.where(missing, np.inf, a)
    order = filled.argsort(axis=0)
    count = np.count_nonzero(~missing, axis=0)
    high = count // 2
    low = np.where(count % 2 == 1, high, high - 1)
    last = a.shape[0] - 1
    low_rank = np.take_along_axis(order, np.clip(low, 0, last)[None], axis=0)
    high_rank = np.take_along_axis(order, np.clip(high, 0, last)[None], axis=0)
    lower = np.take_along_axis(filled, low_rank, axis=0)[0]
    upper = np.take_along_axis(filled, high_rank, axis=0)[0]
    # The callers silenced NumPy's warnings around nanmedian; so does this.
    with np.errstate(invalid="ignore", over="ignore"):
        median = np.stack((lower, upper)).sum(axis=0)
        np.true_divide(median, 2., casting="unsafe", out=median)
    median[count == 0] = np.nan
    return median


def _frozen_copy(array):
    """A read-only copy backed by bytes (as stateful_protocol.freeze_arrays)."""
    array = np.asarray(array)
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


class _CarryoverGPUReference:
    """The reference part of a carry-over GPU state, cut once per reference.

    With ``fixed_reference_carryover`` the reference image and the grid stay
    those of set_reference for the whole analysis, so the templates, their
    rings and border sides, the valid flags, the centres and offsets, the
    point IDs, the self maps and the active/lost flags never change. They are
    cut once (by _gpu_state_snapshot's own code) and frozen into read-only,
    bytes-backed arrays; the provider writes them to the GPU worker once at
    initialization, and the worker client knows them by identity. Every image
    then builds only the per-frame arrays (search centres, template
    generations, update mask, starts, start flags and research thresholds;
    stateful_protocol.CARRY_PER_FRAME_KEYS) in ``frame_state``.

    ``template_sets`` maps a subset size to its template block (templates,
    template_rings, template_edges, template_valid). The block of the analysis
    subset size is the only one the worker is sent. Progressive reduction
    combined with the carry-over cuts the templates of its other subset sizes
    in the worker session, from the reference image sent at init (see the
    comment above CARRY_STATIC_KEYS in stateful_protocol). ``add_template_set``
    stores the block of the analysis size from ``__init__``; only the tests
    call it for another size, with a block cut by ``OpenCVBackend.
    _reference_template_block(ref, centres, size)``.
    """

    POINT_KEYS = ("reference_centers", "offsets", "point_ids", "active", "lost",
                  "self_maps")
    TEMPLATE_KEYS = ("templates", "template_rings", "template_edges", "template_valid")

    def __init__(self, state, subset_size, warp_width=ICGN_AFFINE_WARP_WIDTH):
        self.subset_size = int(subset_size)
        # Width of a start warp: twelve for a quadratic IC-GN (icgn_warp_width).
        self.warp_width = int(warp_width)
        self.point_arrays = {key: _frozen_copy(state[key]) for key in self.POINT_KEYS}
        self.template_sets = {}
        self.add_template_set(self.subset_size, tuple(state[key] for key in self.TEMPLATE_KEYS))

    def add_template_set(self, size, block):
        """Keep the template block ``(templates, rings, edges, valid)`` of ``size``."""
        size = int(size)
        if size in self.template_sets:
            raise ValueError(f"template set {size} already exists")
        n = len(self.point_arrays["point_ids"])
        expected = ((np.float32, (n, size, size)), (np.float32, (n, 4, size)),
                    (np.uint8, (n,)), (np.uint8, (n,)))
        if len(block) != 4 or any(
                np.asarray(array).dtype != dtype or np.asarray(array).shape != shape
                for array, (dtype, shape) in zip(block, expected)):
            raise ValueError(f"template set {size} has the wrong dtype or shape")
        self.template_sets[size] = {key: _frozen_copy(array)
                                    for key, array in zip(self.TEMPLATE_KEYS, block)}

    def frame_state(self, template_epochs, search_centres=None, update_mask=None,
                    carry=None):
        """One call's wire state: this reference part and new per-frame arrays.

        Same keys, order, values and dtypes as _gpu_state_snapshot without the
        cache.
        """
        points = self.point_arrays
        templates = self.template_sets[self.subset_size]
        n = len(points["point_ids"])
        centers = points["reference_centers"]
        return {
            "templates": templates["templates"],
            "template_valid": templates["template_valid"],
            "template_rings": templates["template_rings"],
            "template_edges": templates["template_edges"],
            "reference_centers": centers,
            "search_centers": np.asarray(centers if search_centres is None
                                         else search_centres, dtype=np.float64).copy(),
            "offsets": points["offsets"], "point_ids": points["point_ids"],
            "template_epochs": np.asarray(template_epochs).copy(),
            "active": points["active"], "lost": points["lost"],
            "update_mask": (np.zeros(n, dtype=np.uint8) if update_mask is None
                            else np.asarray(update_mask, dtype=np.uint8).copy()),
            "self_maps": points["self_maps"],
            "start_warps": (np.zeros((n, self.warp_width), dtype=np.float64) if carry is None
                            else np.asarray(carry[0], dtype=np.float64).copy()),
            "has_start": (np.zeros(n, dtype=np.uint8) if carry is None
                          else np.asarray(carry[1], dtype=np.uint8).copy()),
            "research_below": (np.zeros(n, dtype=np.float64) if carry is None
                               else np.asarray(carry[2], dtype=np.float64).copy()),
        }


class _CarryoverFramePreparation:
    """The current image's IC-GN coefficients, computed in a thread.

    The GPU carry-over route starts it before the provider call; the review
    joins it only when a point needs a CPU IC-GN. The value is that of
    OpenCVBackend._icgn_prepare_frame; an exception is raised when the value
    is requested, as when it was prepared there.
    """

    def __init__(self, curr, interp):
        self._curr, self._interp = curr, interp
        self._value = None
        self._error = None
        self._thread = threading.Thread(
            target=self._run, name="shinari-carryover-bspline", daemon=True)
        self._thread.start()

    def _run(self):
        try:
            self._value = OpenCVBackend._icgn_prepare_frame(self._curr, self._interp)
        except BaseException as exc:  # re-raised by result()
            self._error = exc

    def join(self):
        self._thread.join()

    def result(self):
        self._thread.join()
        if self._error is not None:
            raise self._error
        return self._value


def _carryover_precomp(i, context):
    """Reference invariants of point i: shared cache, worker cache, or new."""
    shared = context.get("icgn_pre")
    if shared is not None and shared[i] is not None:
        return shared[i]
    cache = context.get("precomp_cache")
    if cache is not None and i in cache:
        return cache[i]
    poi0 = context["poi0"]
    ss = context["ss"]
    tx = int(round(float(poi0[i, 0])))
    ty = int(round(float(poi0[i, 1])))
    precomp = OpenCVBackend._icgn_precompute_at(
        context["ref_arr"], tx, ty, ss, *_shape_args(icgn_settings_shape(context["icgn"])))
    if cache is not None:
        cache[i] = precomp
    return precomp


def _carry_row_tail(context):
    """Values appended to a carry-over row: none (affine), or six NaNs (quadratic).

    A quadratic IC-GN run appends the six second derivatives of the warp
    (d2u/dx2, d2u/dxdy, d2u/dy2, d2v/dx2, d2v/dxdy, d2v/dy2) to every row of
    _match_carryover_point; the first eleven values keep their meaning.
    """
    icgn = context.get("icgn")
    if icgn is not None and icgn_shape_is_quadratic(icgn_settings_shape(icgn)):
        nan = float("nan")
        return (nan,) * 6
    return ()


def _match_carryover_point(i, context):
    """Match one point against the fixed reference from its carried start.

    The parent prepares each point's start ``init_warp[i]`` (u, v, du/dx,
    du/dy, dv/dx, dv/dy relative to the reference grid), its kind
    ``init_source[i]`` (0: none) and the integer-search centre
    ``search_centres[i]``. With IC-GN, a carried start is refined directly,
    without an integer search, and is accepted when IC-GN passes its gate and
    moves at most ``sr`` along each axis from the start. Otherwise the
    reference template is searched within ``sr`` of the centre and the peak
    is refined from the carried gradients (the ordinary fixed-reference first
    pass when there is no start). A carried solution whose ZNCC falls more
    than CARRY_RESEARCH_DROP below ``expected_score[i]`` is searched as well,
    and the higher ZNCC wins. Parabola/Gaussian only search and fit.

    Returns ``(i, accepted, retryable, u, v, du/dx, du/dy, dv/dx, dv/dy,
    score, kind)`` with ``u, v`` relative to the reference grid point. A
    rejected row is NaN; ``retryable`` is False for a template outside the
    image and for an integer peak on the configured search boundary. With the
    quadratic shape function the start ``init_warp[i]`` has twelve values and
    every row ends with the six second derivatives (_carry_row_tail).
    """
    nan = float("nan")
    failed = (i, False, False, nan, nan, nan, nan, nan, nan, 0.0, CARRY_FAILED)
    if context["spm"] != "icgn":
        return _carryover_peak_fit(i, context)
    failed += _carry_row_tail(context)
    precomp = _carryover_precomp(i, context)
    if precomp is None or precomp[-1]:
        # Outside the image or a flat/degenerate template: no start can help.
        return failed
    source = int(context["init_source"][i])
    start = context["init_warp"][i]
    carried = None
    if source:
        carried = _carryover_start(i, context, precomp)
        expected = float(context["expected_score"][i])
        if carried is not None and not _carryover_correlation_dropped(
                carried[9], expected):
            return carried
    # The start's four gradients, and with the quadratic shape its six
    # second derivatives.
    gradients = (tuple(float(value) for value in start[2:]) if source else None)
    return _carryover_search(i, context, precomp, carried, gradients)


def _carryover_correlation_dropped(score, expected):
    """Whether a carried ZNCC fell CARRY_RESEARCH_DROP below its expected value."""
    return math.isfinite(expected) and score < expected - CARRY_RESEARCH_DROP


def _carryover_peak_fit(i, context):
    """Parabola/Gaussian row: search within ``sr`` of the predicted centre and fit."""
    nan = float("nan")
    failed = (i, False, False, nan, nan, nan, nan, nan, nan, 0.0, CARRY_FAILED)
    poi0 = context["poi0"]
    half, ss, sr = context["half"], context["ss"], context["sr"]
    tpx, tpy = float(poi0[i, 0]), float(poi0[i, 1])
    centre = context["search_centres"][i]
    out = OpenCVBackend._tplmatch_one(
        i, tpx, tpy, float(centre[0]), float(centre[1]), context["ref_arr"],
        context["curr"], half, ss, sr, context["H"], context["W"],
        context["spm"], None, None, None)
    if out is None:
        return failed
    _idx, du, dv, cx, _cy, score = out
    if not math.isfinite(cx):
        return failed
    return (i, True, True, float(du), float(dv), 0.0, 0.0, 0.0, 0.0,
            float(score), CARRY_PEAK_FIT)


def _carryover_start(i, context, precomp):
    """IC-GN from the carried start ``init_warp[i]`` without an integer search.

    Returns the accepted CARRY_FROM_START row, or None when the start's
    integer centre leaves the image, IC-GN is rejected, or the solution moved
    more than ``sr`` along either axis from the start.
    """
    poi0 = context["poi0"]
    half, sr = context["half"], context["sr"]
    H, W = context["H"], context["W"]
    icgn = context["icgn"]
    tpx, tpy = float(poi0[i, 0]), float(poi0[i, 1])
    tx, ty = int(round(tpx)), int(round(tpy))
    start = [float(value) for value in context["init_warp"][i]]
    u0, v0, ux0, uy0, vx0, vy0 = start[:6]
    # Quadratic: the start's second derivatives continue the warp and the
    # refined ones end the row.
    second = tuple(start[6:12])
    quad = [] if second else None
    ru, rv = float(round(u0)), float(round(v0))
    x0, y0 = tx + int(ru), ty + int(rv)
    if half <= x0 < W - half and half <= y0 < H - half:
        u, v, ux, uy, vx, vy, zncc, usable = OpenCVBackend._icgn_refine(
            precomp, context["curr_f32"], float(x0), float(y0),
            (u0 - ru, ux0, uy0, v0 - rv, vx0, vy0) + second,
            icgn[0], icgn[1], icgn[3], **_quad_kw(quad))
        if (usable and math.isfinite(zncc) and zncc >= icgn[2]
                and all(math.isfinite(q) for q in (u, v, ux, uy, vx, vy))
                and all(math.isfinite(q) for q in (quad or ()))):
            # Fixed reference: the template is cut at the integer grid
            # point, so the total displacement is the warp origin x0 plus
            # the refined translation minus that grid point.
            u_total = (x0 + u) - tpx
            v_total = (y0 + v) - tpy
            if abs(u_total - u0) <= sr and abs(v_total - v0) <= sr:
                return (i, True, True, float(u_total), float(v_total),
                        float(ux), float(uy), float(vx), float(vy),
                        float(zncc), CARRY_FROM_START) + tuple(quad or ())
    return None


def _carryover_search(i, context, precomp, carried, gradients):
    """IC-GN row after the integer search within ``sr`` of the predicted centre.

    The peak is refined from ``gradients`` (du/dx, du/dy, dv/dx, dv/dy; zero
    when None; with the quadratic shape followed by the six second
    derivatives). A ``carried`` row is kept unless the search finds a higher
    ZNCC; without one, a rejected refinement follows ``icgn_fallback``.
    """
    nan = float("nan")
    tail = _carry_row_tail(context)
    failed = (i, False, False, nan, nan, nan, nan, nan, nan, 0.0, CARRY_FAILED) + tail
    poi0 = context["poi0"]
    ref, curr = context["ref_arr"], context["curr"]
    half, ss, sr = context["half"], context["ss"], context["sr"]
    H, W = context["H"], context["W"]
    icgn = context["icgn"]
    tpx, tpy = float(poi0[i, 0]), float(poi0[i, 1])
    tx, ty = int(round(tpx)), int(round(tpy))
    centre = context["search_centres"][i]
    detail = OpenCVBackend._tplmatch_one_icgn_detail(
        i, tpx, tpy, ref, curr, half, ss, sr, H, W, context["curr_f32"], icgn,
        precomp, None, search_centre=(float(centre[0]), float(centre[1])),
        gradient_init=gradients)
    if detail is None:
        return failed if carried is None else carried
    (_idx, accepted, may_retry, cx_f, cy_f, ux, uy, vx, vy, zncc) = detail[:10]
    if accepted and (carried is None or float(zncc) > carried[9]):
        return (i, True, True, float(cx_f - tx), float(cy_f - ty),
                float(ux), float(uy), float(vx), float(vy), float(zncc),
                CARRY_FROM_SEARCH) + tuple(detail[10:16])
    if carried is not None:
        # The search found nothing better: keep the carried solution.
        return carried
    if may_retry and icgn[4] == "parabola":
        out = OpenCVBackend._tplmatch_one(
            i, tpx, tpy, float(centre[0]), float(centre[1]), ref, curr,
            half, ss, sr, H, W, "parabola", None, None, None)
        if out is not None and math.isfinite(out[3]):
            grads = gradients[:4] if gradients else (0.0, 0.0, 0.0, 0.0)
            # The peak fit measures no deformation: the start's second
            # derivatives (zero without a start) are carried as its gradients are.
            second = ((tuple(gradients[4:10]) if gradients else (0.0,) * 6)
                      if tail else ())
            return (i, True, True, float(out[1]), float(out[2]), *grads,
                    float(out[5]), CARRY_FALLBACK_FIT) + second
    return (i, False, bool(may_retry), nan, nan, nan, nan, nan,
            nan, 0.0, CARRY_FAILED) + tail


class _ChainOutcome(NamedTuple):
    """The progressive chain of one point on the combined carry-over path."""

    match: ProgressivePointMatch
    icgn_attempted: bool    # the selected subset was refined by IC-GN
    icgn_accepted: bool     # that refinement passed the IC-GN gate
    retained: bool          # rejected; icgn_fallback="parabola" kept the chain's value


def _match_progressive_carryover_point(i, context):
    """Match one point with the carry-over and progressive reduction both on.

    ``context`` is that of _match_carryover_point plus ``progressive``: the
    subset sequence (ending at ``ss``) and the refinement search radii. The
    point's start ``init_warp[i]`` (its own previous solution, else a
    neighbour's prediction, else its own older solution; kind
    ``init_source[i]``, 0 without a start) is the prediction.

    IC-GN (since 1.23.0): every point runs the progressive chain in every
    image before anything else, so that a carried start which IC-GN would
    pull to another texture match cannot bypass the large subsets. The
    capture range is ``sr`` around the predicted displacement rounded to
    whole pixels (the grid point without a start), and the stages use the
    parabola peak fit. At every stage of a point with a start, the reference
    template is warped by the start's four first derivatives (du/dx, du/dy,
    dv/dx, dv/dy; never by a quadratic start's second derivatives), so that a
    rotation or strain the start already holds does not decorrelate the
    translation-only search (progressive_dic.match_seeded_subset,
    ``template_gradient``). Zero gradients and a warped template outside the
    image match the plain template. The last accepted subset is refined once
    by IC-GN from the chain's displacement and the start's gradients (with
    the quadratic shape also its second derivatives; zero without a start).
    That refinement is the point's value; the carried start is not solved
    and compared with it. A rejected refinement follows ``icgn_fallback``.
    When the first, largest subset fails, _match_carryover_point solves the
    point unchanged (IC-GN from the carried start, and the integer search
    when that fails or loses correlation).

    Parabola/Gaussian (the order of 1.20.0): a point with a start keeps the
    search of _match_carryover_point; the chain, with the selected peak fit
    and the plain templates, runs only for a point without a start and when
    that search fails.

    Returns ``(row, outcome)``: a row of _match_carryover_point (kinds
    CARRY_FROM_PROGRESSIVE and CARRY_PROGRESSIVE_FALLBACK_FIT mark chain
    results), and None when the chain did not run (IC-GN: the target subset
    leaves the image), otherwise _ChainOutcome.
    """
    nan = float("nan")
    failed = (i, False, False, nan, nan, nan, nan, nan, nan, 0.0, CARRY_FAILED)
    sequence, radii = context["progressive"]
    poi0 = context["poi0"]
    ss, sr = context["ss"], context["sr"]
    tpx, tpy = float(poi0[i, 0]), float(poi0[i, 1])
    source = int(context["init_source"][i])
    start = context["init_warp"][i]
    predicted = (float(start[0]), float(start[1])) if source else None

    def run_chain(subpixel_method, **template):
        return match_progressive_point(
            context["ref_arr"], context["curr"], (tpx, tpy),
            subset_sequence=sequence, capture_radius=sr,
            refine_search_radii=radii, subpixel_method=subpixel_method,
            subpixel_offset=OpenCVBackend._subpixel_offset,
            predicted_displacement_xy=predicted, **template)

    if context["spm"] != "icgn":
        searched = _carryover_peak_fit(i, context) if source else None
        if searched is not None and searched[1]:
            return searched, None
        match = run_chain(context["spm"])
        outcome = _ChainOutcome(match, False, False, False)
        if match.selected_subset_size is not None and match.displacement_xy is not None:
            du, dv = match.displacement_xy
            return ((i, True, True, float(du), float(dv), 0.0, 0.0, 0.0, 0.0,
                     float(match.correlation), CARRY_FROM_PROGRESSIVE), outcome)
        # The first subset failed; a point with a start was already searched.
        return (searched if searched is not None
                else _carryover_peak_fit(i, context)), outcome

    icgn = context["icgn"]
    tail = _carry_row_tail(context)
    failed += tail
    precomp = _carryover_precomp(i, context)
    if precomp is None:
        # The target subset leaves the image, as for the carry-over alone.
        return failed, None
    # The start's four first derivatives warp the template of every stage.
    # Only then is the keyword passed, so a point without a start runs the
    # chain exactly as progressive reduction does.
    template = ({"template_gradient": tuple(float(value) for value in start[2:6])}
                if source else {})
    match = run_chain("parabola", **template)
    if match.selected_subset_size is None or match.displacement_xy is None:
        # The first subset failed: the carry-over procedure alone.
        return (_match_carryover_point(i, context),
                _ChainOutcome(match, False, False, False))
    # The start's gradients and, with the quadratic shape, second derivatives.
    gradients = (tuple(float(value) for value in start[2:]) if source else None)
    size = int(match.selected_subset_size)
    refined = OpenCVBackend._progressive_icgn_refine_warp(
        tpx, tpy, context["ref_arr"], context["curr_f32"], size,
        match.displacement_xy, icgn, precomp if size == ss else None,
        gradient_init=gradients)
    if refined is not None:
        u, v, ux, uy, vx, vy, zncc = refined[:7]
        return ((i, True, True, u, v, ux, uy, vx, vy, zncc,
                 CARRY_FROM_PROGRESSIVE) + tuple(refined[7:13]),
                _ChainOutcome(match, True, True, False))
    if icgn[4] == "parabola":
        du, dv = match.displacement_xy
        grads = gradients[:4] if gradients else (0.0, 0.0, 0.0, 0.0)
        second = ((tuple(gradients[4:10]) if gradients else (0.0,) * 6)
                  if tail else ())
        return ((i, True, True, float(du), float(dv), *grads,
                 float(match.correlation), CARRY_PROGRESSIVE_FALLBACK_FIT) + second,
                _ChainOutcome(match, True, False, True))
    # Missing; the neighbour-seeded retry of _match_carryover can solve it.
    return ((i, False, not precomp[-1], nan, nan, nan, nan, nan, nan, 0.0,
             CARRY_FAILED) + tail, _ChainOutcome(match, True, False, False))


class OpenCVBackend(DICBackend):
    """
    Local-subset DIC using OpenCV.

    TplMatch   : normalized cross-correlation (TM_CCOEFF_NORMED)
    """

    def __init__(
        self,
        params: DICParameters,
        *,
        zncc_provider: Optional[ZNCCMatchProvider] = None,
    ) -> None:
        validate_active_dic_method(params)
        self.params = params
        self._progressive_config = progressive_subset_config_from_params(params)
        # A successfully constructed backend owns the provider and closes it.
        self._pool: Optional[ThreadPoolExecutor] = None
        self._cpu_execution_context = None
        self._cpu_execution_plan = None
        self._cpu_point_executor = None
        self._cpu_point_record: Dict[str, Any] = {}
        self._cpu_point_fallback_reason = None
        self._cpu_point_reset_required = False
        self._zncc_provider = None
        if zncc_provider is not None:
            self._zncc_provider = zncc_provider
        if self._zncc_provider is not None:
            try:
                self._validate_zncc_provider_configuration()
            except Exception:
                # Construction failed before ownership transfer; the caller
                # remains responsible for the supplied provider.
                self._zncc_provider = None
                raise
        self._progressive_last_diagnostics: Dict[str, Any] = {}
        self.last_icgn_candidate_diagnostics: Optional[Dict[str, Any]] = None
        self._ref: Optional[np.ndarray] = None
        self._intensity_norm: Optional[IntensityNormalization] = None
        self._match_input_dtype: Optional[np.dtype] = None
        self._poi: Optional[np.ndarray] = None   # shape (N, 2) float32 (current position being tracked)
        self._poi0: Optional[np.ndarray] = None  # original grid (unchanged; base for accumulated displacement)
        self._grid_shape: Tuple[int, int] = (0, 0)
        # Points re-matched near their neighbours or held without a
        # measurement, summed over the frames of this engine.
        self._tracking_review: Dict[str, int] = {"rematched": 0, "held": 0}
        self._n_workers: int = 1                  # resolved value (determined by _resolve_workers)
        self._global_motion_tracker: Optional[GlobalMotionTracker] = None
        self._global_motion_external_anchor = None
        self._gm_last_transform = np.eye(3, dtype=np.float64)[:2]
        # Inverse-mapped coordinates from the last image for which both
        # global tracking and that point's local matching succeeded.
        self._gm_material_coordinates: Optional[np.ndarray] = None
        self.last_search_centres: Optional[np.ndarray] = None
        self.last_global_motion_diagnostics: Optional[Dict[str, Any]] = None
        # Retain the old estimator for explicit diagnostics and comparisons.
        # Product GMC search centres come from GlobalMotionTracker below.
        self._gm_template: Optional[np.ndarray] = None
        self._gm_origin: Tuple[int, int] = (0, 0)   # template top-left in frame0 (full resolution)
        self._gm_scale: int = 1                     # downscale factor
        self._gm_scale_xy: Tuple[float, float] = (1.0, 1.0)
        self._gm_ds_size: Optional[Tuple[int, int]] = None
        self._gm_reference_ds: Optional[np.ndarray] = None
        self._gm_last_offset: Tuple[float, float] = (0.0, 0.0)
        self._gm_min_corr: float = 0.3
        self._gm_min_phase_response: float = 0.1
        # NOTE: Per-subset state for adaptive reference update
        self._a_tmpl: Optional[List[np.ndarray]] = None  # each subset's current template
        # (ring, edges) of each template, cut from the same image (_icgn_reference_ring)
        self._a_ring: Optional[List[Tuple[np.ndarray, int]]] = None
        self._a_pos: Optional[np.ndarray] = None         # (N,2) each subset's tracked position
        self._a_template_offset: Optional[np.ndarray] = None  # material point minus integer crop center [px]
        self._a_fail: Optional[np.ndarray] = None        # (N,) consecutive-failure count
        self._a_lost: Optional[np.ndarray] = None        # (N,) bool lost flag
        # A sequential reference changes the source image after every frame.
        # Once a material point has no finite displacement, a later match at
        # the same array index is therefore not evidence that the *same* point
        # was recovered. Keep that point lost until set_reference() creates a
        # new material-point grid. Fixed-reference analysis does not use this.
        self._sequential_lost: Optional[np.ndarray] = None
        self._gpu_state_epoch = 0
        self._gpu_frame_index = 0
        self._gpu_template_epochs: Optional[np.ndarray] = None
        self._gpu_last_update_mask: Optional[np.ndarray] = None
        # NOTE: Cross-frame cache of the IC-GN reference precomputation (SD
        # image, inverse Hessian). With a fixed reference
        # (update_reference=False), the template does not change across
        # frames, so it is computed once and reused. The cache is a
        # read-only tuple, so it is safe under thread parallelism. Discarded
        # on any path that changes the reference (set_reference / sequential
        # update).
        self._icgn_precomp: Optional[List] = None
        # For adaptive reference update: when template i is updated, reset [i] to None for lazy recomputation.
        self._a_precomp: Optional[List] = None
        # Two 3x3 self-correlation maps per adaptive template: full subset
        # and its interior for an image-edge match. No old full frames are held.
        self._a_peak_self: Optional[List[np.ndarray]] = None
        # Fixed-reference carry-over state (DICParameters.fixed_reference_carryover):
        # each point's last accepted solution relative to the reference grid
        # (u, v, du/dx, du/dy, dv/dx, dv/dy), its ZNCC, and the number of
        # analysed images since it was accepted (-1: never accepted).
        self._carry_warp: Optional[np.ndarray] = None
        self._carry_score: Optional[np.ndarray] = None
        self._carry_age: Optional[np.ndarray] = None
        # Points with an unbroken record in the combined path (see _carryover_trust_review).
        self._carry_anchor: Optional[np.ndarray] = None
        self._carry_cpu_invariants: Optional[_PointInvariants] = None
        # Per-sequence counts of how the carried points were obtained.
        self._carryover_record: Dict[str, int] = {}
        self.last_carryover_diagnostics: Optional[Dict[str, Any]] = None
        # GPU carry-over: the reference part of the worker state, cut once per
        # reference, and the processes of the review's CPU re-solves
        # (carryover_review) with their record.
        self._carry_gpu_reference: Optional[_CarryoverGPUReference] = None
        self._carry_review_pool = None
        self._carry_review_record: Dict[str, Any] = {}

    @property
    def name(self) -> str:
        suffix = "+ProgressiveSubset" if self._progressive_config.enabled else ""
        if suffix and self.params.fixed_reference_carryover:
            suffix += "+Carryover"
        return f"OpenCV/{self.params.method}{suffix}"

    @property
    def intensity_normalization(self) -> Optional[Dict[str, Any]]:
        """Return a detached record of the fixed reference mapping."""
        if self._intensity_norm is None:
            return None
        return _intensity_normalization_record(self._intensity_norm)

    @property
    def last_progressive_diagnostics(self) -> Dict[str, Any]:
        """Return a detached summary for the most recently processed frame."""
        detached = dict(self._progressive_last_diagnostics)
        reasons = detached.get("fallback_reasons")
        if isinstance(reasons, dict):
            detached["fallback_reasons"] = dict(reasons)
        return detached

    @property
    def execution_record(self) -> Dict[str, Any]:
        """Return detached execution facts for the selected CPU or GPU path."""
        record = self._device_execution_record()
        if any(self._tracking_review.values()):
            record["tracking_review"] = dict(self._tracking_review)
        if self._carryover_record:
            record["carryover"] = dict(self._carryover_record)
        if self._carry_review_record:
            record["carryover_review"] = dict(self._carry_review_record)
        return record

    def _device_execution_record(self) -> Dict[str, Any]:
        if self._zncc_provider is None:
            if self._cpu_execution_plan is None:
                return {}
            from copy import deepcopy
            record = self._cpu_execution_plan.to_record()
            record.update(self._cpu_point_record)
            if self._cpu_point_executor is not None:
                record.update(self._cpu_point_executor.execution_record)
            processes = (self._cpu_execution_plan.mode == "processes"
                         and self._cpu_point_fallback_reason is None)
            record.update({
                "actual_mode": "processes" if processes else "threads",
                "actual_workers": (self._cpu_execution_plan.workers if processes
                                   else self._resolve_workers()),
                "fallback_reason": self._cpu_point_fallback_reason,
            })
            return {"cpu_point_parallel": deepcopy(record)}
        value = getattr(self._zncc_provider, "execution_record", {})
        return dict(value) if isinstance(value, dict) else {}

    def set_cpu_execution_context(self, *, frame_count, worker_limit=None,
                                  memory_budget_bytes=None) -> None:
        """Opt in only sequence owners that know their CPU/RAM/time budget."""
        self._close_cpu_point_executor()
        self._cpu_execution_context = {
            "frame_count": frame_count, "worker_limit": worker_limit,
            "memory_budget_bytes": memory_budget_bytes,
        }
        self._cpu_execution_plan = None
        self._cpu_point_record = {}
        self._cpu_point_fallback_reason = None

    def _close_cpu_point_executor(self) -> None:
        executor = self._cpu_point_executor
        if executor is not None:
            executor.close()
            self._cpu_point_record.update(executor.execution_record)
            self._cpu_point_executor = None

    def _prepare_cpu_point_execution(self) -> None:
        if (self._cpu_execution_context is None or self._zncc_provider is not None
                or self._cpu_execution_plan is not None or self._ref is None
                or self._poi0 is None):
            return
        from .cpu_point_policy import plan_cpu_point_execution
        self._cpu_execution_plan = plan_cpu_point_execution(
            self.params, point_count=len(self._poi0), image_shape=self._ref.shape,
            image_itemsize=self._ref.dtype.itemsize, **self._cpu_execution_context)
        if self._cpu_execution_plan.mode != "processes":
            return
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        from .cpu_point_execution import CPUPointExecutor, CPUPointCancelled
        try:
            executor = CPUPointExecutor(
                self._cpu_execution_plan.workers, len(self._poi0),
                is_cancelled=lambda: bool(
                    getattr(self, "_cancellation_check", None)
                    and self._cancellation_check()),
            )
            self._cpu_point_executor = executor
            # Start before preparing GMC, so startup failure cannot advance it.
            executor.start()
        except CPUPointCancelled:
            raise
        except Exception:
            logger.warning("CPU point worker startup failed; using subset threads",
                           exc_info=True)
            self._close_cpu_point_executor()
            self._cpu_point_fallback_reason = "startup_failed"

    def _match_cpu_points(self, mode, context):
        executor = self._cpu_point_executor
        if executor is None:
            return None
        from .cpu_point_execution import CPUPointExecutionError
        try:
            return executor.match(mode, context)
        except CPUPointExecutionError:
            # The executor has returned no partial rows and parent reference
            # decisions have not run. Retry only these same prepared points;
            # never call process_frame() or GMC.update() a second time.
            logger.warning("CPU point batch failed; retrying its points with threads",
                           exc_info=True)
            self._close_cpu_point_executor()
            self._cpu_point_fallback_reason = "worker_failed"
            return None

    def _check_cpu_point_cancellation(self) -> None:
        if (self._cpu_execution_plan is not None
                and self._cpu_execution_plan.mode == "processes"):
            check = getattr(self, "_cancellation_check", None)
            if check is not None and check():
                from .cpu_point_execution import CPUPointCancelled
                raise CPUPointCancelled(tr("停止されました"))

    def _validate_zncc_provider_configuration(self) -> None:
        """Raise ValueError if the settings are not supported by an explicit provider."""
        unsupported: List[str] = []
        if self.params.method != "TplMatch":
            unsupported.append("method")
        stateful = bool(getattr(self._zncc_provider, "supports_stateful", False))
        if self.params.update_reference and not stateful:
            unsupported.append("update_reference")
        if self.params.global_motion_comp and not stateful:
            unsupported.append("global_motion_comp")
        if self.params.adaptive_reference and not stateful:
            unsupported.append("adaptive_reference")
        if self.params.fixed_reference_carryover and not (
                stateful and bool(getattr(self._zncc_provider, "supports_carryover", False))):
            unsupported.append("fixed_reference_carryover")
        if self._progressive_config.enabled and not bool(getattr(self._zncc_provider, "supports_progressive", False)):
            unsupported.append("progressive_subset")
        # Declaring both features separately does not cover the combination:
        # plain carry-over rows contain no progressive chain. A provider with
        # supports_progressive_carryover offers match_progressive_carryover.
        if (self._progressive_config.enabled and self.params.fixed_reference_carryover
                and not bool(getattr(self._zncc_provider,
                                     "supports_progressive_carryover", False))):
            unsupported.append("progressive_subset+fixed_reference_carryover")
        allowed_subpixel = ("parabola", "gaussian")
        if bool(getattr(self._zncc_provider, "supports_icgn", False)):
            allowed_subpixel = ("parabola", "gaussian", "icgn")
        if self.params.subpixel_method not in allowed_subpixel:
            unsupported.append("subpixel_method")
        if (
            self.params.subpixel_method == "icgn"
            and str(self.params.icgn_fallback) != "nan"
            and not stateful
        ):
            unsupported.append("icgn_fallback")
        # A provider refines with the shape function it declares; one without
        # the quadratic declaration would return affine warps.
        if (self.params.subpixel_method == "icgn"
                and icgn_shape_is_quadratic(self.params.icgn_shape)
                and not bool(getattr(self._zncc_provider, "supports_icgn_quadratic", False))):
            unsupported.append("icgn_shape")
        if unsupported:
            raise ValueError(
                tr("明示的なGPU照合は固定参照のTplMatchでのみ使用できます。"
                   "未対応設定: {settings}").format(
                    settings=", ".join(unsupported)
                )
            )

    def _resolve_workers(self) -> int:
        """Resolve params.n_workers and return the actual worker count."""
        limit = (None if self._cpu_execution_context is None
                 else self._cpu_execution_context["worker_limit"])
        if self._cpu_execution_plan is not None:
            limit = self._cpu_execution_plan.worker_limit
        return resolve_subset_workers(self.params, worker_limit=limit)

    def _get_pool(self) -> Optional[ThreadPoolExecutor]:
        """Get the ThreadPoolExecutor for subset parallelism (created lazily).

        Returns None when the worker count is 1, and the caller falls back accordingly.
        """
        if self._cpu_point_executor is not None:
            self._n_workers = self._cpu_point_executor.workers
            return None
        n = self._resolve_workers()
        self._n_workers = n
        if n <= 1:
            return None
        if self._pool is None or self._pool._max_workers != n:  # type: ignore[attr-defined]
            if self._pool is not None:
                self._pool.shutdown(wait=False)
            self._pool = ThreadPoolExecutor(
                max_workers=n,
                thread_name_prefix="dic-subset",
            )
            # Run each cv2 call single-threaded to avoid contending with
            # cv2's own internal threads (parallelism is instead gained via
            # the ThreadPoolExecutor on the Python side).
            try:
                # Process-wide OpenCV limit remains in effect after this pool closes.
                cv2.setNumThreads(1)
            except Exception:
                pass
            logger.info("DIC サブセット並列ワーカー: %d スレッド", n)
        return self._pool

    def close(self) -> None:
        """Release the subset pool, review processes and explicit matching provider."""
        self._close_cpu_point_executor()
        if (self._cpu_execution_plan is not None
                and self._cpu_execution_plan.mode == "processes"):
            self._cpu_point_reset_required = True
        try:
            self._stop_carry_review_pool()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=False)
                self._pool = None
            if self._zncc_provider is not None:
                self._zncc_provider.close()

    def _stop_carry_review_pool(self, reason: Optional[str] = None) -> None:
        """Close the GPU carry-over review processes; ``reason`` disables new ones."""
        pool = getattr(self, "_carry_review_pool", None)
        self._carry_review_pool = None
        if pool is not None:
            try:
                pool.close()
            finally:
                self._carry_review_record.update(pool.execution_record)
        if reason is not None:
            self._carry_review_record["fallback_reason"] = reason

    def _carry_review_pool_for(self, count: int):
        """The ready review processes for a call with ``count`` points, or None.

        None means that this process solves the call: too few points, no
        processes for the CPU or memory budget, a failed start, or processes
        still starting (they start at the first call with enough points and
        are used once they report ready, so no image waits for them).
        """
        if count < CARRY_REVIEW_PROCESS_MIN_JOBS:
            return None
        record = self._carry_review_record
        if record.get("fallback_reason") is not None or record.get("processes") == 0:
            return None
        pool = self._carry_review_pool
        if pool is None:
            from .carryover_review import CarryoverReviewPool, plan_review_workers
            context = self._cpu_execution_context or {}
            workers, reason = plan_review_workers(
                self.params, self._ref.shape, image_itemsize=self._ref.dtype.itemsize,
                worker_limit=context.get("worker_limit"),
                memory_budget_bytes=context.get("memory_budget_bytes"))
            record.update(processes=workers, plan_reason=reason)
            if workers < 2:
                return None
            pool = CarryoverReviewPool(
                workers, self._ref, int(self.params.subset_size),
                is_cancelled=lambda: bool(
                    getattr(self, "_cancellation_check", None)
                    and self._cancellation_check()))
            try:
                pool.start()
            except Exception:
                logger.warning("Carry-over review processes did not start; "
                               "solving the review here", exc_info=True)
                try:
                    pool.close()
                finally:
                    record.update(pool.execution_record, fallback_reason="startup_failed")
                return None
            self._carry_review_pool = pool
        from .carryover_review import CarryoverReviewError
        try:
            ready = pool.ready()
        except CarryoverReviewError:
            logger.warning("Carry-over review processes did not become ready; "
                           "solving the review here", exc_info=True)
            self._stop_carry_review_pool("startup_failed")
            return None
        return pool if ready else None

    def _carry_review_resolver(self, icgn_pre, half, H, W, icgn):
        """Solve review jobs ``(i, tpx, tpy, seed_x, seed_y, seed)`` of one image.

        Each job is solved exactly as by the review's own per-point code:
        reference invariants from ``icgn_pre`` (or computed for the point),
        then _icgn_seed_retry_one with the coefficients of the image. The
        review processes run the same function on the same inputs, so the
        results, returned in job order, do not depend on where they ran.
        """
        max_dev = float(getattr(self.params, "icgn_seed_retry_max_dev", 2.0))
        frame = (int(half), int(H), int(W), tuple(icgn), max_dev)
        ss = int(self.params.subset_size)

        def solve_here(jobs, coefficients):
            results = []
            for (i, tpx, tpy, seed_x, seed_y, seed) in jobs:
                precomp = icgn_pre[i] if icgn_pre is not None else None
                if precomp is None:
                    tx = int(round(float(tpx)))
                    ty = int(round(float(tpy)))
                    precomp = self._icgn_precompute_at(
                        self._ref, tx, ty, ss, *_shape_args(icgn_settings_shape(icgn)))
                    if precomp is None:
                        results.append(None)
                        continue
                results.append(self._icgn_seed_retry_one(
                    i, tpx, tpy, seed_x, seed_y, seed, coefficients, half, H, W,
                    icgn, precomp, max_dev=max_dev))
            return results

        def resolve(jobs, coefficients):
            record = self._carry_review_record
            pool = self._carry_review_pool_for(len(jobs))
            if pool is not None:
                from .carryover_review import CarryoverReviewError
                from .cpu_point_execution import CPUPointCancelled
                try:
                    results = pool.solve(jobs, coefficients, frame)
                except CPUPointCancelled:
                    self._stop_carry_review_pool()
                    raise
                except CarryoverReviewError:
                    logger.warning("Carry-over review processes failed; solving the "
                                   "review here", exc_info=True)
                    self._stop_carry_review_pool("worker_failed")
                else:
                    record["process_points"] = record.get("process_points", 0) + len(jobs)
                    return results
            record["engine_points"] = record.get("engine_points", 0) + len(jobs)
            return solve_here(jobs, coefficients)

        return resolve

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _to_gray(img: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()

    def set_reference(
        self,
        image: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        self._close_cpu_point_executor()
        self._cpu_execution_plan = None
        self._cpu_point_record = {}
        self._cpu_point_fallback_reason = None
        self._cpu_point_reset_required = False
        # The review processes hold the previous reference image.
        self._stop_carry_review_pool()
        self._carry_review_record = {}
        self._carry_gpu_reference = None
        self._intensity_region = native_intensity_region(self.params, roi)
        if intensity_mode_is_native(self.params):
            source = np.asarray(image)
            integer_source = (source.dtype.kind in "ui") and (source.ndim == 2)
            region = self._intensity_region
            native = (to_native_float32(source) if region is None
                      else to_native_float32(source, region=region))
            gray = self._to_gray(native)
            self._intensity_norm = compute_intensity_normalization(
                gray, roi, integer_source=integer_source, source_dtype=str(source.dtype),
                stage=INTENSITY_STAGE_BEFORE_PREPROCESS,
            )
            self._match_input_dtype = None
            gray = (apply_intensity_normalization(gray, self._intensity_norm)
                    if region is None else apply_intensity_normalization(
                        gray, self._intensity_norm, region=region))
            gray = preprocess_for_dic(gray, self.params)
        else:
            self._intensity_norm = None
            gray = self._to_gray(image)
            gray = preprocess_for_dic(gray, self.params)
            self._match_input_dtype = gray.dtype
            if gray.dtype in EIGHT_BIT_UNIT_DTYPES:
                gray32 = to_native_float32(gray)
                self._intensity_norm = compute_intensity_normalization(
                    gray32, roi,
                    integer_source=(gray.dtype.kind in "ui"),
                    source_dtype=str(gray.dtype),
                    stage=INTENSITY_STAGE_AFTER_PREPROCESS,
                )
                gray = apply_intensity_normalization(gray32, self._intensity_norm)
        h, w = gray.shape
        rx, ry, rw, rh = roi if roi else (0, 0, w, h)

        # Subset centers use half-open intervals: [half, image_size-half)
        # intersected with [roi_start+half, roi_end-half). This keeps the full
        # odd-sized subset inside both image and ROI. Search range affects
        # the current-frame search only; its window is clipped at image edges.
        half = self.params.subset_size // 2

        sy = max(half, ry + half)
        ey = min(h - half, ry + rh - half)
        sx = max(half, rx + half)
        ex = min(w - half, rx + rw - half)

        if sy >= ey or sx >= ex:
            raise ValueError(
                tr("ROI が小さすぎます。サブセットサイズを小さくするか、ROI を大きく設定してください。")
            )

        ys = np.arange(sy, ey, self.params.step_size)
        xs = np.arange(sx, ex, self.params.step_size)
        self._grid_shape = (len(ys), len(xs))
        xx, yy = np.meshgrid(xs, ys)
        self._poi = np.column_stack((xx.ravel(), yy.ravel())).astype(np.float32)
        # Keep the original material-point grid for cumulative displacement:
        # current position - poi0. Sequential reference updates only move poi.
        self._poi0 = self._poi.copy()
        self._ref = gray
        self._sequential_lost = np.zeros(len(self._poi), dtype=bool)
        self._global_motion_tracker = (
            GlobalMotionTracker(image, roi, params=self.params) if self.params.global_motion_comp else None
        )
        self._global_motion_external_anchor = None
        self.last_global_motion_diagnostics = None
        self._gm_last_transform = np.eye(3, dtype=np.float64)[:2]
        self._gm_material_coordinates = (
            self._poi0.astype(np.float64).copy()
            if self.params.global_motion_comp and (
                self.params.update_reference or self.params.adaptive_reference)
            else None)
        self.last_search_centres = None

        # Retained legacy diagnostic estimator: compare each frame directly
        # with a downscaled reference crop. Product GMC no longer consumes
        # this estimator; it uses the image-only similarity trajectory above.
        self._gm_template = None
        self._gm_last_offset = (0.0, 0.0)
        self._gm_scale_xy = (1.0, 1.0)
        self._gm_ds_size = None
        self._gm_reference_ds = None
        if self.params.global_motion_comp and self._poi0.size > 0:
            gx0 = max(0, int(np.floor(self._poi0[:, 0].min())) - half)
            gy0 = max(0, int(np.floor(self._poi0[:, 1].min())) - half)
            gx1 = min(w, int(np.ceil(self._poi0[:, 0].max())) + half + 1)
            gy1 = min(h, int(np.ceil(self._poi0[:, 1].max())) + half + 1)
            bw, bh = gx1 - gx0, gy1 - gy0
            # Keep genuine search margin on every side.  Using the entire
            # grid bounding box makes a full-frame/edge-touching ROI almost
            # the size of the image; translated frames then lose an edge and
            # their normalized correlation falls below the acceptance limit.
            # Candidate crops use 60% of the grid extent, with at least one
            # subset. Texture and margin scores below select the crop; it need
            # not represent every independently moving part of the specimen.
            tw = min(bw, max(int(self.params.subset_size), int(round(0.60 * bw))))
            th = min(bh, max(int(self.params.subset_size), int(round(0.60 * bh))))
            # Do not assume the ROI centre contains texture.  A legitimate
            # specimen can be uniform in the middle and carry speckles only
            # near an edge; TM_CCOEFF_NORMED on a constant template reports a
            # spurious perfect score and a huge offset.  Score a
            # small 3x3 set of same-sized candidate crops and retain the most
            # textured one.  Symmetric search padding below makes an off-centre
            # reference crop safe for signed motion as well.
            x_starts = sorted({gx0, gx0 + max(0, (bw - tw) // 2), gx1 - tw})
            y_starts = sorted({gy0, gy0 + max(0, (bh - th) // 2), gy1 - th})
            best = None
            centre_x = gx0 + 0.5 * (bw - tw)
            centre_y = gy0 + 0.5 * (bh - th)
            radius_x = max(1.0, 0.5 * (bw - tw))
            radius_y = max(1.0, 0.5 * (bh - th))
            for cy0 in y_starts:
                for cx0 in x_starts:
                    candidate = gray[cy0:cy0 + th, cx0:cx0 + tw]
                    texture = float(np.std(candidate.astype(np.float64)))
                    # Among sufficiently textured choices, favour search
                    # margin.  Pure max(std) tends to pick an image corner,
                    # which loses the textured band for the opposite signed
                    # translation.  A truly flat centre still scores zero and
                    # therefore cannot beat a textured peripheral crop.
                    margin_x = 0.25 + 0.75 * (
                        1.0 - min(1.0, abs(cx0 - centre_x) / radius_x))
                    margin_y = 0.25 + 0.75 * (
                        1.0 - min(1.0, abs(cy0 - centre_y) / radius_y))
                    score = texture * margin_x * margin_y
                    if best is None or score > best[0]:
                        best = (score, texture, cx0, cy0, candidate)
            assert best is not None
            _score, texture, gx0, gy0, region = best
            gx1 = gx0 + tw
            gy1 = gy0 + th
            bw, bh = gx1 - gx0, gy1 - gy0
            # Downscale toward a target template max side of ~96px (the
            # global offset can be coarse -- the local search refines it).
            scale = max(1, int(round(max(bw, bh) / 96.0)))
            self._gm_scale = scale
            if scale > 1 and region.shape[0] >= scale and region.shape[1] >= scale:
                # Resize the whole reference with the exact mapping used for
                # every current frame, then crop.  Independently resizing an
                # arbitrary-width crop introduces a small scale mismatch that
                # destroys fine-speckle correlation.
                ds_w = max(1, w // scale)
                ds_h = max(1, h // scale)
                ref_ds = cv2.resize(
                    gray, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
                scale_x = float(w) / float(ds_w)
                scale_y = float(h) / float(ds_h)
                sx0 = max(0, min(ds_w - 1, int(round(gx0 / scale_x))))
                sy0 = max(0, min(ds_h - 1, int(round(gy0 / scale_y))))
                sx1 = max(sx0 + 1, min(ds_w, int(round(gx1 / scale_x))))
                sy1 = max(sy0 + 1, min(ds_h, int(round(gy1 / scale_y))))
                self._gm_template = ref_ds[sy0:sy1, sx0:sx1].copy()
                self._gm_origin = (sx0 * scale_x, sy0 * scale_y)
                self._gm_scale_xy = (scale_x, scale_y)
                self._gm_ds_size = (ds_w, ds_h)
            else:
                self._gm_scale = 1
                self._gm_template = region.copy()
                self._gm_origin = (gx0, gy0)
                self._gm_scale_xy = (1.0, 1.0)
                self._gm_ds_size = (w, h)
            # A constant/near-constant template has no unique correlation
            # peak.  Treat global-motion estimation as unavailable instead of
            # accepting OpenCV's arbitrary score/location.
            if (self._gm_template is not None
                    and float(np.std(self._gm_template.astype(np.float64)))
                    <= max(1e-6, texture * 1e-6)):
                self._gm_template = None
            # Keep a complete-frame reference for the independent phase
            # fallback.  Its scale is capped separately from the ROI template:
            # a small ROI in a 4K image must not make every fallback allocate
            # and transform the full-resolution frame.
            phase_ratio = max(1.0, float(max(w, h)) / 512.0)
            phase_w = max(2, min(w, int(round(w / phase_ratio))))
            phase_h = max(2, min(h, int(round(h / phase_ratio))))
            if (phase_w, phase_h) == (w, h):
                # ``self._ref`` already owns this immutable array. Phase
                # correlation makes private scratch copies before OpenCV.
                self._gm_reference_ds = gray
            else:
                self._gm_reference_ds = np.ascontiguousarray(cv2.resize(
                    gray, (phase_w, phase_h), interpolation=cv2.INTER_AREA))

        # NOTE: Initializes per-subset templates for adaptive reference update (cut out from frame0)
        self._a_tmpl = None
        self._a_ring = None
        self._a_template_offset = None
        self._a_precomp = None
        self._a_peak_self = None
        if self.params.adaptive_reference:
            ss = self.params.subset_size
            n = self._poi0.shape[0]
            tmpls: List[np.ndarray] = []
            rings: List[Tuple[np.ndarray, int]] = []
            for i in range(n):
                x = int(round(self._poi0[i, 0])); y = int(round(self._poi0[i, 1]))
                t = gray[y - half:y + half + 1, x - half:x + half + 1]
                # Zero-pad if smaller than ss at the edge (guarantees matching size for matchTemplate)
                if t.shape != (ss, ss):
                    pad = np.zeros((ss, ss), dtype=gray.dtype)
                    pad[:t.shape[0], :t.shape[1]] = t
                    t = pad
                tmpls.append(np.ascontiguousarray(t))
                rings.append(self._icgn_reference_ring(gray, x, y, half))
            self._a_tmpl = tmpls
            self._a_ring = rings
            self._a_pos = self._poi0.copy()
            self._a_template_offset = np.zeros((n, 2), dtype=np.float64)
            self._a_fail = np.zeros(n, dtype=np.int32)
            self._a_lost = np.zeros(n, dtype=bool)
            self._a_precomp = [None] * n
            if self.params.subpixel_method != "icgn":
                self._a_peak_self = [
                    self._reference_peak_maps(
                        tmpls[i], gray, int(round(self._poi0[i, 0])),
                        int(round(self._poi0[i, 1])))
                    for i in range(n)
                ]

        # A new reference grid starts without carried solutions; the first
        # analysed image is searched around the grid (or the GMC prediction).
        # A quadratic IC-GN carries twelve values per point (icgn_warp_width).
        n_points = self._poi0.shape[0]
        self._carry_warp = np.zeros(
            (n_points, self._carry_warp_width()), dtype=np.float64)
        self._carry_score = np.zeros(n_points, dtype=np.float64)
        self._carry_age = np.full(n_points, -1, dtype=np.int64)
        self._carry_anchor = np.zeros(n_points, dtype=bool)
        self._carry_cpu_invariants = None
        self._carryover_record = {}
        self.last_carryover_diagnostics = None

        # NOTE: The reference changed, so discard the IC-GN precomputation cache
        self._icgn_precomp = None

        if self._zncc_provider is not None:
            # The provider receives the exact grayscale/preprocessed reference
            # and grid used by this backend.  Initialization failures are
            # deliberately not caught here: an explicit provider must never
            # degrade into a hidden CPU execution within one engine.
            set_preparer = getattr(self._zncc_provider, "set_frame_preparer", None)
            if callable(set_preparer):
                set_preparer(self.prepare_matching_frame)
            self._gpu_state_epoch = 0
            self._gpu_frame_index = 0
            self._gpu_template_epochs = np.zeros(len(self._poi0), dtype=np.int64)
            self._gpu_last_update_mask = np.zeros(len(self._poi0), dtype=np.uint8)
            stateful_arguments = {}
            if self._uses_stateful_provider():
                state = self._gpu_state_snapshot()
                if self.params.fixed_reference_carryover:
                    # The reference part is cut once here and sent once; every
                    # image then sends only its per-frame arrays.
                    self._carry_gpu_reference = _CarryoverGPUReference(
                        state, int(self.params.subset_size),
                        warp_width=self._carry_warp_width())
                    state = self._gpu_state_snapshot()
                stateful_arguments = {"stateful_state": state}
            self._zncc_provider.initialize(
                self._ref,
                self._poi0.copy(),
                self.params,
                **stateful_arguments,
            )

        logger.info(
            "参照画像設定: グリッド %dx%d (%d 点), バックエンド=%s",
            *self._grid_shape,
            self._poi.shape[0],
            self.name,
        )

    @staticmethod
    def _subpixel_offset(
        corr_map: np.ndarray, mx: int, my: int, method: str = "parabola"
    ) -> Tuple[float, float]:
        """Return the subpixel displacement via a 3-point fit around the integer peak (mx, my).

        method="parabola": parabolic fit on the correlation values themselves (legacy, default).
        method="gaussian" : parabolic fit on log(correlation value) = a Gaussian fit.
            Reduces the parabolic fit's inherent integer bias (peak locking)
            when the correlation peak is close to Gaussian-shaped. Falls back
            to parabola when any of the 3 points is non-positive, since the
            log cannot be taken.

        Each axis requires both immediate neighbors. A boundary axis returns
        zero offset; the other axis can still be fitted. For Gaussian fitting,
        all samples used by either observable axis must exceed 1e-6; otherwise
        both observable axes use a parabola. Flat denominators and offsets
        outside +/-1 px also return zero. Symmetric interior peaks can return
        (0, 0), so zero does not by itself indicate an unobservable peak.
        """
        h, w = corr_map.shape
        x_interior = 0 < mx < w - 1
        y_interior = 0 < my < h - 1
        if not x_interior and not y_interior:
            return 0.0, 0.0
        c = float(corr_map[my, mx])
        cxm = float(corr_map[my, mx - 1]) if x_interior else 0.0
        cxp = float(corr_map[my, mx + 1]) if x_interior else 0.0
        cym = float(corr_map[my - 1, mx]) if y_interior else 0.0
        cyp = float(corr_map[my + 1, mx]) if y_interior else 0.0

        dx = 0.0
        dy = 0.0
        if method == "gaussian":
            # Taking the log requires all 3 points (per axis) to be positive.
            # Since ZNCC is in [-1,1], fall back to parabola if the peak neighborhood is non-positive.
            # Only observable axes contribute samples to this shared gate.
            gate = [c]
            if x_interior:
                gate.extend((cxm, cxp))
            if y_interior:
                gate.extend((cym, cyp))
            if min(gate) > 1e-6:
                lc = math.log(c)
                if x_interior:
                    lcxm = math.log(cxm); lcxp = math.log(cxp)
                    dx_denom = lcxm - 2.0 * lc + lcxp
                    dx = 0.5 * (lcxm - lcxp) / dx_denom if abs(dx_denom) > 1e-10 else 0.0
                    if dx < -1.0 or dx > 1.0:
                        dx = 0.0
                if y_interior:
                    lcym = math.log(cym); lcyp = math.log(cyp)
                    dy_denom = lcym - 2.0 * lc + lcyp
                    dy = 0.5 * (lcym - lcyp) / dy_denom if abs(dy_denom) > 1e-10 else 0.0
                    if dy < -1.0 or dy > 1.0:
                        dy = 0.0
                return dx, dy
            # Fall back to: parabola

        if x_interior:
            dx_denom = cxm - 2.0 * c + cxp
            dx = 0.5 * (cxm - cxp) / dx_denom if abs(dx_denom) > 1e-10 else 0.0
            # Reject an offset outside the three sampled peak locations.
            if dx < -1.0 or dx > 1.0:
                dx = 0.0
        if y_interior:
            dy_denom = cym - 2.0 * c + cyp
            dy = 0.5 * (cym - cyp) / dy_denom if abs(dy_denom) > 1e-10 else 0.0
            if dy < -1.0 or dy > 1.0:
                dy = 0.0
        return dx, dy

    @staticmethod
    def _reference_peak_maps(tmpl, ref, tx, ty):
        """Calibrate the fitted zero position without assuming zero motion.

        A finite template's self-correlation need not have symmetric neighbors
        around its exact integer match. Keep the 3x3 neighborhood, rather than
        just a fitted offset, so Gaussian and parabolic fallback can use the
        same model on the self and current correlations.
        """
        h, w = tmpl.shape
        maps = np.full((2, 3, 3), np.nan, dtype=np.float32)
        # At an image edge both fits use the same interior template, allowing
        # both +/-1 samples without inventing pixels outside either image.
        if h >= 3 and w >= 3:
            maps[1] = cv2.matchTemplate(
                np.ascontiguousarray(tmpl),
                np.ascontiguousarray(tmpl[1:-1, 1:-1]),
                cv2.TM_CCOEFF_NORMED)
        x0, y0 = tx - w // 2, ty - h // 2
        if (x0 >= 1 and y0 >= 1
                and x0 + w < ref.shape[1] and y0 + h < ref.shape[0]):
            maps[0] = cv2.matchTemplate(
                np.ascontiguousarray(ref[y0 - 1:y0 + h + 1, x0 - 1:x0 + w + 1]),
                np.ascontiguousarray(tmpl), cv2.TM_CCOEFF_NORMED)
        return maps

    @staticmethod
    def _reference_corrected_offset(tmpl, curr, cx, cy, method, self_maps):
        """Fit a peak relative to the reference's own fitted zero position.

        This subtracts an image-measured bias, not a motion threshold. The
        current and self neighborhoods use identical patch sizes, making an
        unchanged image give exactly zero even when the large search patch
        uses a numerically different OpenCV correlation implementation.
        """
        h, w = tmpl.shape
        x0, y0 = cx - w // 2, cy - h // 2
        full = (np.all(np.isfinite(self_maps[0]))
                and x0 >= 1 and y0 >= 1
                and x0 + w < curr.shape[1] and y0 + h < curr.shape[0])
        if full:
            fit_template = tmpl
            patch = curr[y0 - 1:y0 + h + 1, x0 - 1:x0 + w + 1]
            self_map = self_maps[0]
        elif h >= 3 and w >= 3:
            fit_template = tmpl[1:-1, 1:-1]
            patch = curr[y0:y0 + h, x0:x0 + w]
            self_map = self_maps[1]
        else:
            return 0.0, 0.0
        current_map = cv2.matchTemplate(
            np.ascontiguousarray(patch), np.ascontiguousarray(fit_template),
            cv2.TM_CCOEFF_NORMED)
        if method == "gaussian":
            cross = ([1, 1, 1, 0, 2], [1, 0, 2, 1, 1])
            if min(float(np.min(current_map[cross])),
                   float(np.min(self_map[cross]))) <= 1e-6:
                method = "parabola"
        dx, dy = OpenCVBackend._subpixel_offset(current_map, 1, 1, method)
        bx, by = OpenCVBackend._subpixel_offset(self_map, 1, 1, method)
        return dx - bx, dy - by

    @staticmethod
    def _image_edge_axis_offset(
        curr: np.ndarray, tmpl: np.ndarray, x0: int, y0: int,
        axis: int, side: int, method: str,
    ) -> float:
        """Refine an image-edge peak using a template without its edge row/column."""
        H, W = curr.shape
        ss_y, ss_x = tmpl.shape
        if axis == 0 and side == -1:
            if x0 < 0 or x0 + ss_x + 1 > W:
                return 0.0
            sub = tmpl[:, 1:]
            strip = curr[y0:y0 + ss_y, x0:x0 + ss_x + 1]
        elif axis == 0 and side == 1:
            if x0 - 1 < 0 or x0 + ss_x > W:
                return 0.0
            sub = tmpl[:, :-1]
            strip = curr[y0:y0 + ss_y, x0 - 1:x0 + ss_x]
        elif axis == 1 and side == -1:
            if y0 < 0 or y0 + ss_y + 1 > H:
                return 0.0
            sub = tmpl[1:, :]
            strip = curr[y0:y0 + ss_y + 1, x0:x0 + ss_x]
        elif axis == 1 and side == 1:
            if y0 - 1 < 0 or y0 + ss_y > H:
                return 0.0
            sub = tmpl[:-1, :]
            strip = curr[y0 - 1:y0 + ss_y, x0:x0 + ss_x]
        else:
            return 0.0
        if sub.shape[1 if axis == 0 else 0] < 2:
            return 0.0
        if strip.dtype != sub.dtype:
            strip = strip.astype(np.float32, copy=False)
            sub = sub.astype(np.float32, copy=False)
        r = cv2.matchTemplate(
            np.ascontiguousarray(strip), np.ascontiguousarray(sub),
            cv2.TM_CCOEFF_NORMED,
        ).ravel()
        if r.size != 3 or not np.all(np.isfinite(r)):
            return 0.0
        cm, c0, cp = float(r[0]), float(r[1]), float(r[2])
        if method == "gaussian" and min(cm, c0, cp) > 1e-6:
            cm, c0, cp = math.log(cm), math.log(c0), math.log(cp)
        denom = cm - 2.0 * c0 + cp
        if not denom < -1e-10:
            return 0.0
        d = 0.5 * (cm - cp) / denom
        if d < -1.0 or d > 1.0:
            return 0.0
        return d

    @staticmethod
    def _peak_on_response_boundary(
        response: np.ndarray,
        peak_xy: Tuple[int, int],
        *,
        image_clipped_left: bool = False,
        image_clipped_right: bool = False,
        image_clipped_top: bool = False,
        image_clipped_bottom: bool = False,
    ) -> bool:
        """Return whether the integer peak saturates the configured search.

        A peak on a user-configured search-range edge is rejected because the
        true peak may be outside that range.  A different geometry occurs when
        the search patch is shortened by the *physical image edge*: the first
        or last response cell can then be the fully visible, correct template
        position (for example zero displacement at a full-image ROI edge).
        ``image_clipped_*`` distinguishes those observable cells from genuine
        configured-range saturation.  A one-cell response remains
        unobservable and is always rejected.
        """
        height, width = response.shape
        peak_x, peak_y = (int(value) for value in peak_xy)
        return (
            width <= 1
            or height <= 1
            or (peak_x <= 0 and not image_clipped_left)
            or (peak_y <= 0 and not image_clipped_top)
            or (peak_x >= width - 1 and not image_clipped_right)
            or (peak_y >= height - 1 and not image_clipped_bottom)
        )

    @staticmethod
    def _match_centers_on_search_boundary(
        center_x: np.ndarray,
        center_y: np.ndarray,
        matched_x: np.ndarray,
        matched_y: np.ndarray,
        half: int,
        subset_size: int,
        search_range: int,
        image_height: int,
        image_width: int,
    ) -> np.ndarray:
        """Array form of ``_match_center_on_search_boundary`` for every point.

        Returns a boolean mask equal to calling the scalar check on each
        point.  Rounding, clipping, the one-cell response rejection and the
        1e-6 px tolerance use the same float64 arithmetic.
        """
        cx = np.asarray(center_x, dtype=np.float64)
        cy = np.asarray(center_y, dtype=np.float64)
        mx = np.asarray(matched_x, dtype=np.float64)
        my = np.asarray(matched_y, dtype=np.float64)
        # Python round() and np.rint both round halves to even.
        search_x = np.rint(cx).astype(np.int64)
        search_y = np.rint(cy).astype(np.int64)
        x0 = np.maximum(0, search_x - half - search_range)
        y0 = np.maximum(0, search_y - half - search_range)
        x1 = np.minimum(image_width, search_x + half + search_range + 1)
        y1 = np.minimum(image_height, search_y + half + search_range + 1)
        response_width = x1 - x0 - subset_size + 1
        response_height = y1 - y0 - subset_size + 1
        degenerate = (response_width <= 1) | (response_height <= 1)
        min_x = (x0 + half).astype(np.float64)
        max_x = (x0 + response_width - 1 + half).astype(np.float64)
        min_y = (y0 + half).astype(np.float64)
        max_y = (y0 + response_height - 1 + half).astype(np.float64)
        image_clipped_left = (search_x - half - search_range) < 0
        image_clipped_right = (
            (search_x + half + search_range + 1) > image_width
        )
        image_clipped_top = (search_y - half - search_range) < 0
        image_clipped_bottom = (
            (search_y + half + search_range + 1) > image_height
        )
        tolerance = 1e-6
        saturated = (
            ((np.abs(mx - min_x) <= tolerance) & ~image_clipped_left)
            | ((np.abs(mx - max_x) <= tolerance) & ~image_clipped_right)
            | ((np.abs(my - min_y) <= tolerance) & ~image_clipped_top)
            | ((np.abs(my - max_y) <= tolerance) & ~image_clipped_bottom)
        )
        return degenerate | saturated

    @staticmethod
    def _store_provider_icgn_rows(
        rows: Any,
        n: int,
        poi0: np.ndarray,
        displacements: np.ndarray,
        new_poi: np.ndarray,
        scores: np.ndarray,
        *,
        boundary_score: float,
        max_iter: int,
    ) -> np.ndarray:
        """Validate and store ``(n, 12)`` IC-GN rows; return the ``(n, 4)`` affine gradients.

        Mirrors the CPU IC-GN paths: the matched centre is a NumPy float64 in
        those paths, so ``cx - poi0`` is evaluated in float64 and rounded to
        float32 on storage; rejected points keep NaN displacement, an
        unchanged tracked position and correlation 0.0, except that a peak on
        the configured search boundary stores ``boundary_score`` (NaN in the
        plain path, 0.0 when the neighbour-seeded retry pass is active).
        A result that is not 12 columns wide raises the invalid-format error.
        """
        try:
            matrix = np.asarray(rows, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError(
                tr("GPU照合結果に数値でない値が含まれています。")
            ) from exc
        if matrix.ndim != 2 or matrix.shape[1] != 12:
            raise RuntimeError(
                tr("GPU照合結果の形式が不正です（各点は12要素が必要です）。")
            )
        if matrix.shape[0] != n:
            raise RuntimeError(
                tr("GPU照合結果の点数が参照画像の格子点数と一致しません。")
            )
        if not np.array_equal(matrix[:, 0], np.arange(n, dtype=np.float64)):
            raise RuntimeError(
                tr("GPU照合結果の点番号または順序が不正です。")
            )
        status = matrix[:, 10]
        if not np.all(np.isfinite(status)) or not np.array_equal(status, np.rint(status)):
            raise RuntimeError(
                tr("GPU照合結果に数値でない値が含まれています。")
            )
        if np.any(status < 0) or np.any(status > _GPU_ICGN_STATUS_MAX):
            raise RuntimeError(
                tr("GPU照合結果の採否の情報が不正です。")
            )
        iterations = matrix[:, 11]
        if (
            not np.all(np.isfinite(iterations))
            or np.any(iterations != np.rint(iterations))
            or np.any(iterations < 0)
            or np.any(iterations > max_iter)
        ):
            raise RuntimeError(
                tr("GPU照合結果の採否の情報が不正です。")
            )
        accepted = (status == 0) | (status == 1)
        boundary = status == 9
        if not np.all(np.isfinite(matrix[accepted, 1:10])):
            raise RuntimeError(
                tr("GPU照合結果に数値でない値が含まれています。")
            )
        if np.any(~np.isnan(matrix[~accepted, 1:10])):
            raise RuntimeError(
                tr("GPU照合結果の採否の情報が不正です。")
            )
        matched_x = matrix[:, 3]
        matched_y = matrix[:, 4]
        base_x = poi0[:, 0].astype(np.float64)
        base_y = poi0[:, 1].astype(np.float64)
        displacements[accepted, 0] = (matched_x[accepted] - base_x[accepted]).astype(np.float32)
        displacements[accepted, 1] = (matched_y[accepted] - base_y[accepted]).astype(np.float32)
        new_poi[accepted, 0] = matched_x[accepted]
        new_poi[accepted, 1] = matched_y[accepted]
        scores[accepted] = matrix[accepted, 5]
        displacements[~accepted] = np.nan
        scores[~accepted] = 0.0
        scores[boundary] = boundary_score
        affine = np.full((n, 4), np.nan, dtype=np.float64)
        affine[accepted] = matrix[accepted, 6:10]
        return affine

    @staticmethod
    def _store_provider_rows(
        rows: Any,
        n: int,
        poi0: np.ndarray,
        displacements: np.ndarray,
        new_poi: np.ndarray,
        scores: np.ndarray,
        half: int,
        ss: int,
        sr: int,
        H: int,
        W: int,
    ) -> None:
        """Validate and store a provider's ``(n, 6)`` result array at once.

        This is the array counterpart of the per-tuple loop in
        ``process_frame``: the same checks raise the same errors, points whose
        matched centre saturates the configured search are stored as NaN, and
        accepted points are stored with the same rounding.  In that loop
        ``cx - poi0[idx, 0]`` subtracts a Python float from a NumPy scalar of
        ``poi0``'s dtype, which NumPy evaluates in that dtype; the array form
        casts the matched centre to the same dtype before subtracting.
        """
        try:
            matrix = np.asarray(rows, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError(
                tr("GPU照合結果に数値でない値が含まれています。")
            ) from exc
        if matrix.ndim != 2 or matrix.shape[1] != 6:
            raise RuntimeError(
                tr("GPU照合結果の形式が不正です（各点は6要素が必要です）。")
            )
        if matrix.shape[0] != n:
            raise RuntimeError(
                tr("GPU照合結果の点数が参照画像の格子点数と一致しません。")
            )
        if not np.array_equal(matrix[:, 0], np.arange(n, dtype=np.float64)):
            raise RuntimeError(
                tr("GPU照合結果の点番号または順序が不正です。")
            )
        if not np.all(np.isfinite(matrix[:, 1:])):
            raise RuntimeError(
                tr("GPU照合結果に数値でない値が含まれています。")
            )
        matched_x = matrix[:, 3]
        matched_y = matrix[:, 4]
        correlation = matrix[:, 5]
        boundary = OpenCVBackend._match_centers_on_search_boundary(
            poi0[:, 0], poi0[:, 1], matched_x, matched_y,
            half, ss, sr, H, W,
        )
        keep = ~boundary
        subtract_dtype = poi0.dtype if poi0.dtype.kind == "f" else np.float64
        kept_x = matched_x[keep].astype(subtract_dtype)
        kept_y = matched_y[keep].astype(subtract_dtype)
        displacements[keep, 0] = kept_x - poi0[keep, 0]
        displacements[keep, 1] = kept_y - poi0[keep, 1]
        new_poi[keep, 0] = matched_x[keep]
        new_poi[keep, 1] = matched_y[keep]
        scores[keep] = correlation[keep]
        displacements[boundary] = np.nan
        scores[boundary] = np.nan

    @staticmethod
    def _match_center_on_search_boundary(
        center_x: float,
        center_y: float,
        matched_x: float,
        matched_y: float,
        half: int,
        subset_size: int,
        search_range: int,
        image_height: int,
        image_width: int,
    ) -> bool:
        """Reconstruct the response boundary for a compact GPU match tuple.

        The explicit GPU provider returns the refined centre but not the
        integer peak. Its supported fixed-reference geometry is the same
        clipped search used by the CPU path. At a configured search boundary,
        the subpixel offset is zero; on an image-clipped side it comes from
        ``_image_edge_axis_offset``. This permits a final product-side safety
        check without changing the worker protocol.
        """
        search_x = int(round(center_x))
        search_y = int(round(center_y))
        x0 = max(0, search_x - half - search_range)
        y0 = max(0, search_y - half - search_range)
        x1 = min(image_width, search_x + half + search_range + 1)
        y1 = min(image_height, search_y + half + search_range + 1)
        response_width = x1 - x0 - subset_size + 1
        response_height = y1 - y0 - subset_size + 1
        if response_width <= 1 or response_height <= 1:
            return True
        min_x = float(x0 + half)
        max_x = float(x0 + response_width - 1 + half)
        min_y = float(y0 + half)
        max_y = float(y0 + response_height - 1 + half)
        image_clipped_left = search_x - half - search_range < 0
        image_clipped_right = (
            search_x + half + search_range + 1 > image_width
        )
        image_clipped_top = search_y - half - search_range < 0
        image_clipped_bottom = (
            search_y + half + search_range + 1 > image_height
        )
        tolerance = 1e-6
        return (
            (
                abs(float(matched_x) - min_x) <= tolerance
                and not image_clipped_left
            )
            or (
                abs(float(matched_x) - max_x) <= tolerance
                and not image_clipped_right
            )
            or (
                abs(float(matched_y) - min_y) <= tolerance
                and not image_clipped_top
            )
            or (
                abs(float(matched_y) - max_y) <= tolerance
                and not image_clipped_bottom
            )
        )

    # ------------------------------------------------------------------
    # IC-GN (inverse-compositional Gauss-Newton) affine subset refinement
    # ------------------------------------------------------------------
    # Starting from the integer ZNCC peak, expresses the subset's
    # translation + stretch/shear/rotation as a first-order affine shape
    # function p=(u, du/dx, du/dy, v, dv/dx, dv/dy) and minimizes ZNSSD
    # (zero-normalized SSD). In the inverse-compositional (Baker-Matthews
    # 2004) formulation, the steepest-descent image and the Hessian are
    # **precomputed once from the reference subset**, and each iteration
    # only subpixel-interpolates the current frame to compute the residual
    # (fast). ZNSSD reduces sensitivity to approximately uniform intensity
    # gain/offset changes within a subset; changing texture or noise can still
    # affect the estimate. Each subset is independent -- a pure function that drops into
    # the existing thread parallelism unmodified.
    # The fixed SD/Hessian approximation neglects derivatives of reference
    # intensity normalization (Blaber et al., Appendix A1, equations 19-24).
    # Algorithm references (not claims of source-code identity):
    # Baker & Matthews (2004), https://doi.org/10.1023/B:VISI.0000011205.11775.fd.
    # Blaber, Adair & Antoniou (2015), https://doi.org/10.1007/s11340-015-0009-1.
    # Pan, Li & Tong (2013), https://doi.org/10.1007/s11340-013-9717-6.
    # The final score uses ZNCC = 1 - ZNSSD/2: Pan, Xie & Wang (2010),
    # https://doi.org/10.1364/AO.49.005501.
    # Review: Pan (2018), Meas. Sci. Technol. 29 082001,
    # https://doi.org/10.1088/1361-6501/aac55b.

    @staticmethod
    def _icgn_prepare_frame(curr: np.ndarray, interp: str) -> np.ndarray:
        """Preprocess the current frame for IC-GN sampling (once per frame).

        - "bspline3"/"bspline5": precomputes B-spline coefficients (float64) with
          spline_filter, using order 3 or 5. Each iteration samples these
          coefficients with map_coordinates and prefilter=False. Both calls
          use mode="mirror" so that preparation and sampling share the same
          boundary extension. Non-finite input values are replaced with the
          finite-value median (or zero if none are finite) before filtering
          to prevent non-finite values from propagating through the coefficients.

        Interpolation order and systematic error: Schreier, Braasch & Sutton
        (2000), https://doi.org/10.1117/1.1314593. The interpolation itself
        is computed by SciPy.
        """
        order = icgn_bspline_order(interp)
        from scipy.ndimage import spline_filter
        arr = np.asarray(curr, dtype=np.float64)
        finite = np.isfinite(arr)
        if not finite.all():
            fill = float(np.median(arr[finite])) if finite.any() else 0.0
            logger.warning(
                "icgn_interp=%s: フレームに非有限画素 %d 個 — B-spline 前計算は大域 IIR で"
                "全画素が NaN 化するため、有限値の中央値 %.3g で補填しました。",
                interp, int((~finite).sum()), fill)
            arr = np.where(finite, arr, fill)
        return spline_filter(arr, order=order, mode="mirror")

    @staticmethod
    def _icgn_reference_ring(image: np.ndarray, tx: int, ty: int, half: int):
        """Return ``(ring, edges)``: the pixels just outside a reference subset.

        ``ring`` is float64 ``(4, ss)`` for the subset centred at the integer
        position (tx, ty): the column left of the subset and the column right
        of it (top to bottom), then the row above and the row below it (left
        to right). ``_icgn_precompute`` uses them for the central difference
        at the subset edge. A side outside the image is zero and has its bit
        in ``edges`` (1 left, 2 right, 4 top, 8 bottom); a subset that does
        not lie inside the image has all four bits.
        """
        half = int(half)
        tx, ty = int(tx), int(ty)
        ss = 2 * half + 1
        ring = np.zeros((4, ss), dtype=np.float64)
        height, width = image.shape[:2]
        x0, y0, x1, y1 = tx - half, ty - half, tx + half, ty + half
        if x0 < 0 or y0 < 0 or x1 >= width or y1 >= height:
            return ring, 15
        edges = 0
        if x0 >= 1:
            ring[0] = image[y0:y1 + 1, x0 - 1]
        else:
            edges |= 1
        if x1 + 1 < width:
            ring[1] = image[y0:y1 + 1, x1 + 1]
        else:
            edges |= 2
        if y0 >= 1:
            ring[2] = image[y0 - 1, x0:x1 + 1]
        else:
            edges |= 4
        if y1 + 1 < height:
            ring[3] = image[y1 + 1, x0:x1 + 1]
        else:
            edges |= 8
        return ring, edges

    @staticmethod
    def _icgn_precompute_at(image: np.ndarray, tx: int, ty: int, subset_size: int,
                            shape: str = ICGN_SHAPE_AFFINE):
        """IC-GN invariants of the subset of ``image`` centred at integer (tx, ty).

        Returns ``None`` when the subset leaves the image, otherwise the tuple
        of ``_icgn_precompute`` for the subset, its ring and the shape
        function ``shape``.
        """
        ss = int(subset_size)
        half = ss // 2
        tx, ty = int(tx), int(ty)
        height, width = image.shape[:2]
        if tx - half < 0 or ty - half < 0 or tx + half >= width or ty + half >= height:
            return None
        template = image[ty - half:ty + half + 1, tx - half:tx + half + 1]
        ring, edges = OpenCVBackend._icgn_reference_ring(image, tx, ty, half)
        return OpenCVBackend._icgn_precompute(template, ring, edges, *_shape_args(shape))

    @staticmethod
    def _icgn_precompute(ref_subset: np.ndarray, ring: np.ndarray, edges: int,
                         shape: str = ICGN_SHAPE_AFFINE):
        """Precompute IC-GN invariants (SD image, inverse Hessian, ZNSSD normalization) from the reference subset.

        All ss x ss subset pixels are matched. The reference gradient is the
        central difference; at the subset edge it uses ``ring``, the pixels
        just outside the subset (``_icgn_reference_ring``). Where the subset
        touches the image border (the side's bit in ``edges``), the derivative
        across that side is zero on the edge row or column. A one-sided
        difference there would contain the pixel's own noise, which the
        matching error contains as well, and bias the displacement gradients.

        ``shape`` selects the shape function: ``"affine"`` (first order, six
        warp parameters) or ``"quadratic"`` (second order, twelve; see
        ``_icgn_refine_quadratic``). The quadratic steepest-descent image has
        twelve rows, ``gx`` and then ``gy`` times ``(1, xi, eta, xi^2/2,
        xi*eta, eta^2/2)``, and the caller recognizes it by that row count.

        Returns
        -------
        precomp : tuple
            ``(xi, eta, sd, hess_inv, f_zm, f_norm, half, singular)``.
            When ``singular=True`` the rest are ``None`` (low texture / flat /
            degenerate -> rejected by the caller).
        """
        quadratic = icgn_shape_is_quadratic(shape)
        f = np.asarray(ref_subset, dtype=np.float64)
        ss = f.shape[0] if f.ndim >= 1 else 0
        half = ss // 2
        if f.ndim != 2 or ss < 5 or f.shape[1] != ss:
            return (None, None, None, None, None, None, half, True)
        r = np.asarray(ring, dtype=np.float64)
        if r.shape != (4, ss):
            return (None, None, None, None, None, None, half, True)
        edges = int(edges)

        # Reference gradient (central difference on all subset pixels)
        gx = np.empty((ss, ss), dtype=np.float64)   # df/dx
        gy = np.empty((ss, ss), dtype=np.float64)   # df/dy
        gx[:, 1:-1] = 0.5 * (f[:, 2:] - f[:, :-2])
        gx[:, 0] = 0.0 if edges & 1 else 0.5 * (f[:, 1] - r[0])
        gx[:, -1] = 0.0 if edges & 2 else 0.5 * (r[1] - f[:, -2])
        gy[1:-1, :] = 0.5 * (f[2:, :] - f[:-2, :])
        gy[0, :] = 0.0 if edges & 4 else 0.5 * (f[1, :] - r[2])
        gy[-1, :] = 0.0 if edges & 8 else 0.5 * (r[3] - f[-2, :])
        # Pixel coordinates relative to the subset center (xi, eta)
        idx = np.arange(ss) - half
        xi2d, eta2d = np.meshgrid(idx, idx)        # xi runs along columns, eta along rows
        xi = xi2d.ravel().astype(np.float64)
        eta = eta2d.ravel().astype(np.float64)
        gx = gx.ravel(); gy = gy.ravel()
        if quadratic:
            return OpenCVBackend._icgn_precompute_quadratic(f, xi, eta, gx, gy, half)

        # Steepest-descent image, 6 channels (order p=(u,du/dx,du/dy,v,dv/dx,dv/dy))
        n = xi.size
        sd = np.empty((6, n), dtype=np.float64)
        sd[0] = gx;        sd[1] = gx * xi;  sd[2] = gx * eta
        sd[3] = gy;        sd[4] = gy * xi;  sd[5] = gy * eta

        hess = sd @ sd.T                            # (6,6)
        # ZNSSD reference normalization (all subset pixels)
        f_int = f.ravel()
        f_zm = f_int - f_int.mean()
        f_norm = float(np.sqrt((f_zm * f_zm).sum()))

        # Degeneracy check: flat subset / zero gradient (SSSIG=H[0,0],H[3,3]) / singular Hessian
        # (SSSIG: Pan et al. (2008), https://doi.org/10.1364/OE.16.007037)
        singular = (
            f_norm < 1e-6 or hess[0, 0] < 1e-6 or hess[3, 3] < 1e-6
        )
        hess_inv = None
        if not singular:
            try:
                hess_inv = np.linalg.inv(hess)
                if not np.all(np.isfinite(hess_inv)):
                    singular = True
            except np.linalg.LinAlgError:
                singular = True
        if singular:
            return (None, None, None, None, None, None, half, True)
        return (xi, eta, sd, hess_inv, f_zm, f_norm, half, False)

    @staticmethod
    def _icgn_precompute_quadratic(f, xi, eta, gx, gy, half):
        """The quadratic shape function part of ``_icgn_precompute``.

        Same pixels, gradients and ZNSSD normalization as the affine case;
        the steepest-descent image has twelve rows in the solver order
        ``(u, du/dx, du/dy, d2u/dx2, d2u/dxdy, d2u/dy2, v, ...)``, so the
        rows of ``u`` are ``gx`` times ``(1, xi, eta, xi^2/2, xi*eta,
        eta^2/2)`` and those of ``v`` the same with ``gy``. The degeneracy
        rule is the affine one, applied to the two translation entries.
        """
        n = xi.size
        xx = 0.5 * xi * xi
        xy = xi * eta
        yy = 0.5 * eta * eta
        sd = np.empty((12, n), dtype=np.float64)
        sd[0] = gx;       sd[1] = gx * xi;  sd[2] = gx * eta
        sd[3] = gx * xx;  sd[4] = gx * xy;  sd[5] = gx * yy
        sd[6] = gy;       sd[7] = gy * xi;  sd[8] = gy * eta
        sd[9] = gy * xx;  sd[10] = gy * xy; sd[11] = gy * yy
        hess = sd @ sd.T                            # (12,12)
        f_int = f.ravel()
        f_zm = f_int - f_int.mean()
        f_norm = float(np.sqrt((f_zm * f_zm).sum()))
        singular = (
            f_norm < 1e-6 or hess[0, 0] < 1e-6 or hess[6, 6] < 1e-6
        )
        hess_inv = None
        if not singular:
            try:
                hess_inv = np.linalg.inv(hess)
                if not np.all(np.isfinite(hess_inv)):
                    singular = True
            except np.linalg.LinAlgError:
                singular = True
        if singular:
            return (None, None, None, None, None, None, half, True)
        return (xi, eta, sd, hess_inv, f_zm, f_norm, half, False)

    @staticmethod
    def _icgn_refine(
        precomp,
        curr_f32: np.ndarray,
        x0: float, y0: float,
        p_init: Tuple[float, ...],
        max_iter: int = 20,
        conv_tol: float = 1.0e-3,
        interp: str = "bspline5",
        quad_out: Optional[List[float]] = None,
    ) -> Tuple[float, float, float, float, float, float, float, bool]:
        """Refine the warp p (affine, or quadratic for a quadratic precomp) via IC-GN iteration.

        Parameters
        ----------
        precomp : tuple
            The return value of ``_icgn_precompute``. A quadratic one (twelve
            steepest-descent rows) is refined by ``_icgn_refine_quadratic``.
        curr_f32 : (H, W) ndarray
            Read-only float64 prefiltered B-spline coefficients, as returned
            by _icgn_prepare_frame.
        x0, y0 : float
            The subset center at the integer ZNCC peak (curr coordinates).
            The warp origin.
        p_init : 6-tuple or 12-tuple
            Initial affine (u, du/dx, du/dy, v, dv/dx, dv/dy). Usually (0,...).
            Twelve values add the second derivatives (d2u/dx2, d2u/dxdy,
            d2u/dy2, d2v/dx2, d2v/dxdy, d2v/dy2) for a quadratic precomp;
            the affine refinement uses the first six only.
        quad_out : list, optional
            Receives the six second derivatives of the returned warp (zeros
            for an affine precomp).

        Returns
        -------
        (u, v, dudx, dudy, dvdx, dvdy, zncc, ok)
            ``ok`` means that the returned warp can be sampled with finite
            normalized intensity and does not fold the subset. It does not
            certify convergence or match correctness. Early stopping and the
            iteration cap both evaluate ZNCC at the returned warp; the caller
            applies its acceptance gate, and the limit on the distance from a
            start matched in this image (``_icgn_moved_from_start``).
            Invalid geometry, non-finite updates, flat data, singular solves,
            a non-positive iteration budget or a warp whose Jacobian
            determinant is not positive at every subset pixel
            (``_icgn_warp_folds``) return ``ok=False``; a folded warp also
            returns ZNCC 0.0.
        """
        if _precomp_is_quadratic(precomp):
            return OpenCVBackend._icgn_refine_quadratic(
                precomp, curr_f32, x0, y0, p_init, max_iter, conv_tol, interp,
                quad_out)
        if quad_out is not None:
            quad_out[:] = (tuple(float(v) for v in p_init[6:12])
                           if precomp[-1] and len(p_init) >= 12 else (0.0,) * 6)
        xi, eta, sd, hess_inv, f_zm, f_norm, half, singular = precomp
        p0, p1, p2, p3, p4, p5 = (float(v) for v in tuple(p_init)[:6])
        if singular or int(max_iter) <= 0:
            return (p0, p3, p1, p2, p4, p5, 0.0, False)

        H, W = curr_f32.shape[:2]
        # The B-spline modes sample the float64 coefficients prepared by
        # _icgn_prepare_frame. Their accuracy must be checked for the input
        # images and deformations used in the measurement.
        bspline_order = icgn_bspline_order(interp)

        # Private to this refinement call; never shared across seeds or workers.
        # _icgn_precompute supplies contiguous one-dimensional float64 xi/eta.
        coordinates = np.empty((2, xi.size), dtype=np.float64)
        wy, wx = coordinates[0], coordinates[1]
        # A warp is valid when the inner (ss-2)^2 pixels map inside the image
        # (the rule of 1.18.0, which matched only those). At an image edge an
        # outer pixel may lie up to about 1 px outside the image; it reads the
        # mirror extension of the B-spline.
        side = 2 * int(half) + 1
        inner_x = wx.reshape(side, side)[1:-1, 1:-1]
        inner_y = wy.reshape(side, side)[1:-1, 1:-1]
        term = np.empty_like(xi)
        sampled_values = np.empty(xi.shape, dtype=curr_f32.dtype)

        def sample_normalized():
            # Preserve the exact left-to-right arithmetic of both original expressions.
            np.add(x0, xi, out=wx)
            np.add(wx, p0, out=wx)
            np.multiply(p1, xi, out=term)
            np.add(wx, term, out=wx)
            np.multiply(p2, eta, out=term)
            np.add(wx, term, out=wx)
            np.add(y0, eta, out=wy)
            np.add(wy, p3, out=wy)
            np.multiply(p4, xi, out=term)
            np.add(wy, term, out=wy)
            np.multiply(p5, eta, out=term)
            np.add(wy, term, out=wy)
            if (not np.all(np.isfinite(wx)) or not np.all(np.isfinite(wy))
                    or inner_x.min() < 0.0 or inner_x.max() > W - 1.0
                    or inner_y.min() < 0.0 or inner_y.max() > H - 1.0):
                return None
            from scipy.ndimage import map_coordinates
            g = map_coordinates(curr_f32, coordinates, output=sampled_values,
                                order=bspline_order, mode="mirror", prefilter=False)
            g_zm = g - g.mean()
            g_norm = float(np.sqrt((g_zm * g_zm).sum()))
            if not math.isfinite(g_norm) or g_norm < 1e-6:
                return None
            return g_zm, g_norm

        for _ in range(int(max_iter)):
            sampled = sample_normalized()
            if sampled is None:
                return (p0, p3, p1, p2, p4, p5, 0.0, False)
            g_zm, g_norm = sampled

            # Inverse-compositional Gauss-Newton increment (Baker-Matthews)
            err = (f_norm / g_norm) * g_zm - f_zm
            b = sd @ err
            dp = hess_inv @ b   # (6,) = (du, ddudx, ddudy, dv, ddvdx, ddvdy)
            if not np.all(np.isfinite(dp)):
                return (p0, p3, p1, p2, p4, p5, 0.0, False)

            # Warp composition W(p) <- W(p) . W(dp)^{-1} (3x3 homogeneous representation of the 2x3 affine)
            wp = np.array([[1.0 + p1, p2, p0],
                           [p4, 1.0 + p5, p3],
                           [0.0, 0.0, 1.0]], dtype=np.float64)
            wdp = np.array([[1.0 + dp[1], dp[2], dp[0]],
                            [dp[4], 1.0 + dp[5], dp[3]],
                            [0.0, 0.0, 1.0]], dtype=np.float64)
            try:
                wnew = wp @ np.linalg.inv(wdp)
            except np.linalg.LinAlgError:
                return (p0, p3, p1, p2, p4, p5, 0.0, False)
            if not np.all(np.isfinite(wnew)):
                return (p0, p3, p1, p2, p4, p5, 0.0, False)
            p0 = wnew[0, 2]; p1 = wnew[0, 0] - 1.0; p2 = wnew[0, 1]
            p3 = wnew[1, 2]; p4 = wnew[1, 0];       p5 = wnew[1, 1] - 1.0

            # Convergence: norm of the edge-scaled incremental warp [px]
            stop_mag = math.sqrt(
                dp[0] ** 2 + dp[3] ** 2
                + (half * dp[1]) ** 2 + (half * dp[2]) ** 2
                + (half * dp[4]) ** 2 + (half * dp[5]) ** 2
            )
            if stop_mag < conv_tol:
                break

        # Score and validate the exact warp returned to the caller. The last
        # update can alter both correlation and image-boundary validity.
        sampled = sample_normalized()
        if sampled is None:
            return (p0, p3, p1, p2, p4, p5, 0.0, False)
        g_zm, g_norm = sampled
        diff = f_zm / f_norm - g_zm / g_norm
        zncc = 1.0 - 0.5 * float((diff * diff).sum())
        if _icgn_warp_folds(p1, p2, p4, p5):
            # A diverged refinement can end on a warp that turns the subset
            # over and still pass the ZNCC gate; it is not a deformation.
            return (p0, p3, p1, p2, p4, p5, 0.0, False)
        return (p0, p3, p1, p2, p4, p5, zncc, math.isfinite(zncc))

    @staticmethod
    def _icgn_refine_quadratic(
        precomp, curr_f32, x0, y0, p_init, max_iter, conv_tol, interp, quad_out,
    ) -> Tuple[float, float, float, float, float, float, float, bool]:
        """IC-GN with the quadratic (second-order) shape function.

        The subset offset (xi, eta) maps to (x0 + xi + u(xi, eta),
        y0 + eta + v(xi, eta)) with u = u + u_x xi + u_y eta + u_xx xi^2/2 +
        u_xy xi eta + u_yy eta^2/2 and v likewise (second-order shape
        function: Lu & Cary (2000), https://doi.org/10.1007/BF02326485).
        The iteration is that of ``_icgn_refine``: the same samples, ZNSSD
        error, acceptance and boundary rules, with twelve parameters and the
        inverse composition of ``_quadratic_warp_matrix`` (second-order IC-GN:
        Gao et al. (2015), https://doi.org/10.1016/j.optlaseng.2014.05.013;
        an independent implementation). The early-stop norm extends the affine
        one, which scales the gradient increments by the half width h, with
        the second-order increments at the subset edge: h^2/2 for d2/dx2 and
        d2/dy2, h^2 for d2/dxdy.

        Returns ``_icgn_refine``'s tuple; ``quad_out`` receives (u_xx, u_xy,
        u_yy, v_xx, v_xy, v_yy) of the returned warp.
        """
        xi, eta, sd, hess_inv, f_zm, f_norm, half, singular = precomp
        values = [float(v) for v in p_init]
        if len(values) not in (6, 12):
            raise ValueError("IC-GN start must have 6 or 12 values")
        second = values[6:12] if len(values) == 12 else [0.0] * 6
        # Solver order: u-block (u, ux, uy, uxx, uxy, uyy), then the v-block.
        q = np.array([values[0], values[1], values[2], second[0], second[1], second[2],
                      values[3], values[4], values[5], second[3], second[4], second[5]],
                     dtype=np.float64)

        def returned(zncc, ok):
            if quad_out is not None:
                quad_out[:] = (float(q[3]), float(q[4]), float(q[5]),
                               float(q[9]), float(q[10]), float(q[11]))
            # NumPy float64 scalars, as the affine refinement returns: callers
            # add them to integer centres and subtract float32 grid points,
            # which a Python float would turn into float32 arithmetic.
            return (q[0], q[6], q[1], q[2], q[7], q[8], zncc, ok)

        if singular or int(max_iter) <= 0:
            return returned(0.0, False)

        H, W = curr_f32.shape[:2]
        bspline_order = icgn_bspline_order(interp)
        xx = 0.5 * xi * xi
        xy = xi * eta
        yy = 0.5 * eta * eta
        coordinates = np.empty((2, xi.size), dtype=np.float64)
        wy, wx = coordinates[0], coordinates[1]
        side = 2 * int(half) + 1
        inner_x = wx.reshape(side, side)[1:-1, 1:-1]
        inner_y = wy.reshape(side, side)[1:-1, 1:-1]
        sampled_values = np.empty(xi.shape, dtype=curr_f32.dtype)
        h = float(half)
        h2 = h * h

        def sample_normalized():
            np.copyto(wx, x0 + xi + q[0] + q[1] * xi + q[2] * eta
                      + q[3] * xx + q[4] * xy + q[5] * yy)
            np.copyto(wy, y0 + eta + q[6] + q[7] * xi + q[8] * eta
                      + q[9] * xx + q[10] * xy + q[11] * yy)
            if (not np.all(np.isfinite(wx)) or not np.all(np.isfinite(wy))
                    or inner_x.min() < 0.0 or inner_x.max() > W - 1.0
                    or inner_y.min() < 0.0 or inner_y.max() > H - 1.0):
                return None
            from scipy.ndimage import map_coordinates
            g = map_coordinates(curr_f32, coordinates, output=sampled_values,
                                order=bspline_order, mode="mirror", prefilter=False)
            g_zm = g - g.mean()
            g_norm = float(np.sqrt((g_zm * g_zm).sum()))
            if not math.isfinite(g_norm) or g_norm < 1e-6:
                return None
            return g_zm, g_norm

        for _ in range(int(max_iter)):
            sampled = sample_normalized()
            if sampled is None:
                return returned(0.0, False)
            g_zm, g_norm = sampled
            err = (f_norm / g_norm) * g_zm - f_zm
            dq = hess_inv @ (sd @ err)
            if not np.all(np.isfinite(dq)):
                return returned(0.0, False)
            composed = _compose_quadratic_update(q, dq)
            if composed is None:
                return returned(0.0, False)
            q = composed
            stop_mag = math.sqrt(
                dq[0] ** 2 + dq[6] ** 2
                + (h * dq[1]) ** 2 + (h * dq[2]) ** 2
                + (h * dq[7]) ** 2 + (h * dq[8]) ** 2
                + (0.5 * h2 * dq[3]) ** 2 + (h2 * dq[4]) ** 2 + (0.5 * h2 * dq[5]) ** 2
                + (0.5 * h2 * dq[9]) ** 2 + (h2 * dq[10]) ** 2 + (0.5 * h2 * dq[11]) ** 2
            )
            if stop_mag < conv_tol:
                break

        sampled = sample_normalized()
        if sampled is None:
            return returned(0.0, False)
        g_zm, g_norm = sampled
        diff = f_zm / f_norm - g_zm / g_norm
        zncc = 1.0 - 0.5 * float((diff * diff).sum())
        if _icgn_warp_folds(q[1], q[2], q[7], q[8],
                            (q[3], q[4], q[5], q[9], q[10], q[11]), xi, eta):
            # As in _icgn_refine: a folded warp is not a deformation.
            return returned(0.0, False)
        return returned(zncc, math.isfinite(zncc))

    @staticmethod
    def _zncc(a: np.ndarray, b: np.ndarray) -> float:
        """Compute the zero-normalized cross-correlation (ZNCC)."""
        if a.shape != b.shape or a.size == 0:
            return 0.0
        af = a.astype(np.float64) - float(a.mean())
        bf = b.astype(np.float64) - float(b.mean())
        denom = float(np.sqrt((af * af).sum() * (bf * bf).sum()))
        if denom < 1e-10:
            return 0.0
        return float((af * bf).sum() / denom)

    def _estimate_global_offset(self, curr: np.ndarray) -> Tuple[float, float]:
        """Legacy diagnostic estimate of translation relative to frame0.

        Product GMC uses GlobalMotionTracker instead. This independent
        estimator remains available to reproduce old-versus-new diagnostics.

        Runs matchTemplate between frame0's downscaled grid-bbox template and
        the whole downscaled curr frame to find the best matching location
        (search extends beyond the local subset search radius). Frames are
        compared independently against frame0, preserving frame-level
        parallelism.
        If the crop-template correlation is low, phase correlation on the
        complete downscaled reference is used as an independent fallback
        (Kuglin & Hines (1975), IEEE International Conference on Cybernetics
        and Society, pp. 163-165; no DOI).
        When neither estimate is trustworthy, zero is returned rather than a
        stale offset from a different frame/direction.
        """
        tmpl = self._gm_template
        ref_ds = self._gm_reference_ds
        if tmpl is None and ref_ds is None:
            return (0.0, 0.0)
        scale = max(1, int(self._gm_scale))
        ds_size = getattr(self, "_gm_ds_size", None)
        if ds_size is not None and ds_size != (curr.shape[1], curr.shape[0]):
            curr_ds = cv2.resize(
                curr, ds_size, interpolation=cv2.INTER_AREA)
        else:
            curr_ds = curr
        target_dtype = tmpl.dtype if tmpl is not None else curr_ds.dtype
        if curr_ds.dtype != target_dtype:
            curr_ds = curr_ds.astype(target_dtype, copy=False)
        template_accepted = False
        max_val = float("nan")
        max_loc = (0, 0)
        if (tmpl is not None
                and curr_ds.shape[0] >= tmpl.shape[0]
                and curr_ds.shape[1] >= tmpl.shape[1]):
            # A template that touches an image edge must still be able to move in
            # either direction.  Matching directly inside ``curr_ds`` only offers
            # non-negative top-left positions, so a full-frame ROI could never
            # report a negative shift (and had almost no positive search margin).
            # Padding by one template extent makes all partially visible template
            # positions representable while keeping the search bounded by the
            # deliberately down-scaled template size.
            pad_y = max(0, int(tmpl.shape[0]) - 1)
            pad_x = max(0, int(tmpl.shape[1]) - 1)
            search = cv2.copyMakeBorder(
                curr_ds,
                pad_y,
                pad_y,
                pad_x,
                pad_x,
                cv2.BORDER_CONSTANT,
                value=0,
            )
            res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            template_accepted = (
                np.isfinite(max_val)
                and max_val >= self._gm_min_corr
                and not self._peak_on_response_boundary(res, max_loc)
            )

        scale_x, scale_y = getattr(
            self, "_gm_scale_xy", (float(scale), float(scale)))
        if template_accepted:
            gdx = float((max_loc[0] - pad_x) * scale_x - self._gm_origin[0])
            gdy = float((max_loc[1] - pad_y) * scale_y - self._gm_origin[1])
            self._gm_last_offset = (gdx, gdy)
            return self._gm_last_offset

        # ``phaseCorrelate`` with a window modifies float32 inputs in place.
        # Always pass private copies so the fixed reference remains unchanged
        # across a long run.
        if ref_ds is not None and min(ref_ds.shape) >= 2:
            if ref_ds.shape != curr.shape:
                curr_phase_source = cv2.resize(
                    curr, (ref_ds.shape[1], ref_ds.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                curr_phase_source = curr
            ref_phase = np.array(
                ref_ds, dtype=np.float32, order="C", copy=True)
            cur_phase = np.array(
                curr_phase_source, dtype=np.float32, order="C", copy=True)
            if (np.all(np.isfinite(ref_phase))
                    and np.all(np.isfinite(cur_phase))
                    and float(np.std(ref_phase)) > 1e-6
                    and float(np.std(cur_phase)) > 1e-6):
                try:
                    window = cv2.createHanningWindow(
                        (ref_phase.shape[1], ref_phase.shape[0]), cv2.CV_32F)
                    (dx_ds, dy_ds), response = cv2.phaseCorrelate(
                        ref_phase, cur_phase, window)
                except cv2.error:
                    logger.warning(
                        "Global-motion phase fallback failed", exc_info=True)
                    dx_ds = dy_ds = response = float("nan")
                if (np.isfinite(dx_ds) and np.isfinite(dy_ds)
                        and np.isfinite(response)
                        and response >= self._gm_min_phase_response):
                    phase_scale_x = float(curr.shape[1]) / float(ref_ds.shape[1])
                    phase_scale_y = float(curr.shape[0]) / float(ref_ds.shape[0])
                    self._gm_last_offset = (
                        float(dx_ds * phase_scale_x),
                        float(dy_ds * phase_scale_y),
                    )
                    return self._gm_last_offset

        # A prior frame can have moved in the opposite direction.  Reusing its
        # offset here silently shifts every local search window to the wrong
        # place; an explicit neutral seed is safer and lets local matching fail
        # visibly if the current frame truly cannot be registered.
        self._gm_last_offset = (0.0, 0.0)
        return self._gm_last_offset

    def _uses_stateful_provider(self):
        return self._zncc_provider is not None and bool(
            self.params.update_reference or self.params.adaptive_reference
            or self.params.global_motion_comp or self.params.fixed_reference_carryover
            or (self.params.subpixel_method == "icgn"
                and self.params.icgn_fallback == "parabola"
                and not self._progressive_config.enabled))

    @staticmethod
    def _reference_template_block(image, centers, subset_size):
        """Templates, rings, border sides and valid flags of one subset size.

        Each template is the ``subset_size`` subset of ``image`` at the rounded
        centre; a subset outside the image stays zero and invalid (edges 15).
        The IC-GN gradient at the template edge uses the pixels just outside
        it, cut from the same image (see _icgn_reference_ring). This is the
        template part of _gpu_state_snapshot for fixed, sequential and
        carry-over states; the tests also use it to cut another size of a
        carry-over reference (_CarryoverGPUReference.add_template_set).
        """
        n = len(centers)
        ss = int(subset_size)
        half = ss // 2
        templates = np.zeros((n, ss, ss), dtype=np.float32)
        rings = np.zeros((n, 4, ss), dtype=np.float32)
        edges = np.full(n, 15, dtype=np.uint8)
        valid = np.zeros(n, dtype=np.uint8)
        for i, (x, y) in enumerate(centers):
            tx, ty = int(round(x)), int(round(y))
            template = image[ty-half:ty+half+1, tx-half:tx+half+1]
            if template.shape == (ss, ss):
                templates[i] = template
                rings[i], edges[i] = OpenCVBackend._icgn_reference_ring(image, tx, ty, half)
                valid[i] = 1
        return templates, rings, edges, valid

    def _gpu_state_snapshot(self, search_centres=None, update_mask=None, carry=None):
        """Copy CPU-owned reference state; never match the current image here.

        ``carry`` is a carry-over frame's ``(starts, has_start,
        research_below)``; otherwise these arrays stay zero. A carry-over
        reference part is cut once by set_reference (_CarryoverGPUReference);
        afterwards only the per-frame arrays are built here.
        """
        if self._carry_gpu_reference is not None:
            return self._carry_gpu_reference.frame_state(
                self._gpu_template_epochs, search_centres, update_mask, carry)
        n = len(self._poi0)
        ss = int(self.params.subset_size)
        half = ss // 2
        self_maps = np.zeros((n, 2, 3, 3), dtype=np.float64)
        if self.params.adaptive_reference:
            templates = np.zeros((n, ss, ss), dtype=np.float32)
            rings = np.zeros((n, 4, ss), dtype=np.float32)
            edges = np.full(n, 15, dtype=np.uint8)
            valid = np.zeros(n, dtype=np.uint8)
            centers = np.asarray(self._a_pos, dtype=np.float64).copy()
            offsets = self._a_template_offset.copy()
            lost = self._a_lost.copy()
            for i, template in enumerate(self._a_tmpl):
                if template.shape == (ss, ss):
                    templates[i] = template
                    valid[i] = 1
                rings[i], edges[i] = self._a_ring[i]
                if self._a_peak_self is not None:
                    self_maps[i] = self._a_peak_self[i]
        else:
            centers = np.asarray(self._poi if self.params.update_reference
                                 else self._poi0, dtype=np.float64).copy()
            offsets = centers - np.rint(centers)
            lost = (self._sequential_lost.copy() if self.params.update_reference
                    else np.zeros(n, dtype=bool))
            templates, rings, edges, valid = self._reference_template_block(
                self._ref, centers, ss)
            if self.params.update_reference and (
                    self.params.subpixel_method != "icgn"
                    or self.params.icgn_fallback == "parabola"):
                for i in np.flatnonzero(valid):
                    tx, ty = int(round(centers[i, 0])), int(round(centers[i, 1]))
                    template = self._ref[ty-half:ty+half+1, tx-half:tx+half+1]
                    self_maps[i] = self._reference_peak_maps(template, self._ref, tx, ty)
        return {
            "templates": templates, "template_valid": valid,
            "template_rings": rings, "template_edges": edges,
            "reference_centers": centers,
            "search_centers": np.asarray(centers if search_centres is None
                                         else search_centres, dtype=np.float64).copy(),
            "offsets": offsets, "point_ids": np.arange(n, dtype=np.int64),
            "template_epochs": self._gpu_template_epochs.copy(),
            "active": (~lost).astype(np.uint8), "lost": lost.astype(np.uint8),
            "update_mask": (np.zeros(n, dtype=np.uint8) if update_mask is None
                            else np.asarray(update_mask, dtype=np.uint8).copy()),
            "self_maps": self_maps,
            "start_warps": (np.zeros((n, self._carry_warp_width()), dtype=np.float64)
                            if carry is None
                            else np.asarray(carry[0], dtype=np.float64).copy()),
            "has_start": (np.zeros(n, dtype=np.uint8) if carry is None
                          else np.asarray(carry[1], dtype=np.uint8).copy()),
            "research_below": (np.zeros(n, dtype=np.float64) if carry is None
                               else np.asarray(carry[2], dtype=np.float64).copy()),
        }

    def _match_stateful_provider(self, curr, displacements, scores, new_poi,
                                 half, search_centres):
        state = self._gpu_state_snapshot(search_centres)
        rows = self._zncc_provider.match_stateful(
            curr, state=state, frame_index=self._gpu_frame_index,
            state_epoch=self._gpu_state_epoch)
        if self.params.adaptive_reference:
            # Both adaptive matchers add the float64 material offset before
            # subtracting the original float32 grid; retain those scalar types.
            results = []
            for row in rows:
                i = int(row[0])
                value = None
                if row[1]:
                    value = tuple(row[2:6])
                results.append((i, value))
            return self._apply_adaptive_matches(
                results, curr, displacements, scores, new_poi, half)
        for row in rows:
            i = int(row[0])
            if not row[1]:
                continue
            cx, cy, score = row[2:5]
            if self.params.subpixel_method != "icgn" or row[12] not in (0., 1.):
                cx, cy = float(cx), float(cy)
            if np.isfinite(cx):
                displacements[i] = [cx-self._poi0[i, 0], cy-self._poi0[i, 1]]
                new_poi[i] = [cx, cy]
            scores[i] = score
        return np.full(len(self._poi0), int(bool(self.params.update_reference)),
                       dtype=np.uint8)

    def _adaptive_match_context(self, curr, half, ss, centres, sr):
        """Collect the read-only inputs of ``_match_adaptive_point``."""
        H, W = curr.shape
        template_offset = self._a_template_offset
        assert template_offset is not None
        spm = self.params.subpixel_method
        # NOTE: IC-GN refinement (composable with adaptive mode too). Rejection is left to the existing fail++/K-consecutive-lost mechanism.
        use_icgn = (spm == "icgn")
        ic_interp = str(self.params.icgn_interp)
        curr_f32 = OpenCVBackend._icgn_prepare_frame(curr, ic_interp) if use_icgn else None
        return {
            "sr": sr,
            "H": H,
            "W": W,
            "curr": curr,
            "half": half,
            "ss": ss,
            "centres": centres,
            "template_offset": template_offset,
            "spm": spm,
            "use_icgn": use_icgn,
            "ic_interp": ic_interp,
            "curr_f32": curr_f32,
            "ic_max": int(self.params.icgn_max_iter),
            "ic_tol": float(self.params.icgn_conv_tol),
            "ic_reject": float(self.params.icgn_reject_zncc),
            "ic_shape": str(self.params.icgn_shape),
            "a_tmpl": self._a_tmpl,
            "a_ring": self._a_ring,
            "a_precomp": self._a_precomp,
            "a_peak_self": self._a_peak_self,
            "lost": self._a_lost,
        }

    def _match_adaptive(self, curr, displacements, scores, new_poi, half, ss,
                        search_centres=None):
        """Per-subset matching for adaptive reference update.

        Matches each subset against its own current template, and based on the ZNCC:
          - >= update_threshold : keep the template (still matches well enough)
          - >= min_correlation  : update the template at the current frame's tracked position (tracks the decorrelation)
          - <  min_correlation  : do not update, fail++ (keep the last-good template). K consecutive failures -> lost (NaN)
        Displacement is accumulated relative to the frame0 grid (poi0). The
        search center is each subset's own tracked position (so it tracks
        translation too).
        IC-GN compares the integer-search seed with the last measured position.
        Its accepted location is also checked without affine deformation: a
        deteriorating integer-match score triggers the existing update threshold
        before the integer search loses the still-refinable correspondence.
        Frames are processed sequentially (since per-subset state is
        carried), but matching within a frame is parallel.
        """
        n = self._poi0.shape[0]
        centres = self._a_pos if search_centres is None else search_centres
        context = self._adaptive_match_context(
            curr, half, ss, centres, self.params.search_range)

        def _match_one(i):
            return _match_adaptive_point(i, context)

        results = self._match_cpu_points("adaptive", context)
        pool = self._get_pool()
        if results is not None:
            pass
        elif pool is None or n < 32:
            results = [_match_one(i) for i in range(n)]
        else:
            n_chunks = min(n, max(1, self._n_workers * 4))
            bounds = np.linspace(0, n, n_chunks + 1).astype(int)
            ranges = [(int(bounds[c]), int(bounds[c + 1]))
                      for c in range(n_chunks) if bounds[c + 1] > bounds[c]]

            def _chunk(rng):
                lo, hi = rng
                return [_match_one(i) for i in range(lo, hi)]

            results = []
            for out in pool.map(_chunk, ranges):
                results.extend(out)

        self._check_cpu_point_cancellation()
        return self._apply_adaptive_matches(
            results, curr, displacements, scores, new_poi, half)

    def _tracking_jump_limit(self) -> float:
        """Neighbour-step difference that triggers tracking review [px].

        Use the smaller of the grid spacing and half the subset width.
        This review threshold is independent of the search range.
        """
        return float(min(int(self.params.step_size),
                         int(self.params.subset_size) // 2))

    def _detect_tracking_jumps(self, steps):
        """Find one-frame steps that disagree with the point's grid neighbours.

        ``steps`` is (n, 2) in pixels, NaN where a point has no candidate.
        Returns ``(mask, neighbour_steps)``, or ``None`` when no point
        disagrees. Comparing steps rather than accumulated displacement keeps
        large true deformation and gradual cracks acceptable, and the common
        step of a rigid motion cancels.
        """
        rows, cols = self._grid_shape
        if rows * cols != len(steps):
            return None
        finite = np.isfinite(steps).all(axis=1)
        if not np.any(finite):
            return None
        limit = self._tracking_jump_limit()
        # Steps within limit/2 of a common value are within limit of each
        # other, which settles almost every frame without the neighbour stack.
        common = np.median(steps[finite], axis=0)
        if np.all(np.abs(steps[finite] - common) <= limit / 2):
            return None
        neighbour_steps = _neighbour_median_steps(steps, (rows, cols))
        with np.errstate(invalid="ignore"):
            mask = finite & np.any(np.abs(steps - neighbour_steps) > limit, axis=1)
        return (mask, neighbour_steps) if np.any(mask) else None

    def _match_adaptive_nearby(self, i, curr, half, centres, radius):
        """Match one point within ``radius`` of its centre, in image coordinates.

        Only a crop is prepared: the B-spline filter of a whole frame costs
        about 80 ms, and a persistent rival asks for this match on every frame.
        """
        H, W = curr.shape
        margin = half + radius + _REMATCH_CROP_MARGIN
        cx, cy = int(round(centres[i, 0])), int(round(centres[i, 1]))
        x0, y0 = max(0, cx - margin), max(0, cy - margin)
        crop = curr[y0:min(H, cy + margin + 1), x0:min(W, cx + margin + 1)]
        origin = np.array((x0, y0), dtype=np.float64)
        context = self._adaptive_match_context(
            crop, half, int(self.params.subset_size), centres - origin, radius)
        _, match = _match_adaptive_point(i, context)
        if match is None:
            return None
        return (match[0] + x0, match[1] + y0, match[2], match[3])

    def _review_adaptive_jumps(self, results, curr, half):
        """Stop a match that left its neighbours from moving the point.

        The highest correlation in a search window can belong to another
        pattern: a template holding a moving bright band scored 0.89 about
        60 px away while the same material still scored 0.88 in place, and
        every later frame then tracked that other material. Correlation
        cannot separate them, so the grid does. A disagreeing point is matched
        again near the position its neighbours predict. A score that would
        keep the template confirms the point. Otherwise the frame has no
        measurement: the template is kept and the search follows the
        neighbours, so the same material can be found once the disturbance
        passes.

        Returns the reviewed results and the (n, 2) step of each held point
        (NaN for other points), or ``None`` when nothing is held.
        """
        T_min = float(self.params.adaptive_min_correlation)
        T_up = float(self.params.adaptive_update_threshold)
        a_pos = self._a_pos
        steps = np.full(a_pos.shape, np.nan, dtype=np.float64)
        for i, match in results:
            if match is not None and match[2] >= T_min:
                steps[i] = (match[0] - a_pos[i, 0], match[1] - a_pos[i, 1])
        found = self._detect_tracking_jumps(steps)
        if found is None:
            return results, None
        mask, neighbour_steps = found
        limit = self._tracking_jump_limit()
        predicted = np.asarray(a_pos, dtype=np.float64) + neighbour_steps
        held = np.full(a_pos.shape, np.nan, dtype=np.float64)
        reviewed = list(results)
        rematched = 0
        for position, (i, _match) in enumerate(results):
            if not mask[i]:
                continue
            nearby = self._match_adaptive_nearby(
                i, curr, half, predicted, int(math.ceil(limit)))
            if (nearby is not None and nearby[2] >= T_up
                    and abs(nearby[0] - predicted[i, 0]) <= limit
                    and abs(nearby[1] - predicted[i, 1]) <= limit):
                reviewed[position] = (i, nearby)
                rematched += 1
            else:
                held[i] = neighbour_steps[i]
        held_count = int(mask.sum()) - rematched
        self._tracking_review["rematched"] += rematched
        self._tracking_review["held"] += held_count
        logger.debug("Tracking review: %d rematched, %d held", rematched, held_count)
        return reviewed, (held if held_count else None)

    def _apply_adaptive_matches(self, results, curr, displacements, scores,
                                new_poi, half):
        """Apply the same CPU-owned tracking decisions to either matcher."""
        results, held = self._review_adaptive_jumps(results, curr, half)
        H, W = curr.shape
        poi0 = self._poi0
        a_tmpl, a_pos = self._a_tmpl, self._a_pos
        template_offset = self._a_template_offset
        a_precomp, a_peak_self = self._a_precomp, self._a_peak_self
        use_icgn = self.params.subpixel_method == "icgn"
        updated = np.zeros(len(poi0), dtype=np.uint8)
        T_up = float(self.params.adaptive_update_threshold)
        T_min = float(self.params.adaptive_min_correlation)
        K = int(self.params.adaptive_max_fail)
        for (i, m) in results:
            if held is not None and np.isfinite(held[i, 0]):
                # Not a failure of this material: only the neighbours moved
                # the search, so no count can turn the point lost.
                a_pos[i] += held[i]
                displacements[i] = [np.nan, np.nan]; scores[i] = 0.0
                new_poi[i] = a_pos[i]
                continue
            if m is None:
                self._a_fail[i] += 1
                if self._a_fail[i] >= K:
                    self._a_lost[i] = True
                displacements[i] = [np.nan, np.nan]; scores[i] = 0.0
                new_poi[i] = a_pos[i]
                continue
            mcx, mcy, zncc, translation_zncc = m
            if zncc >= T_min:
                a_pos[i, 0] = mcx; a_pos[i, 1] = mcy
                self._a_fail[i] = 0
                displacements[i] = [mcx - poi0[i, 0], mcy - poi0[i, 1]]
                scores[i] = zncc
                new_poi[i] = [mcx, mcy]
                if zncc < T_up or (use_icgn and translation_zncc < T_up):
                    # Starting to decorrelate -> update the template at the current frame's tracked position (cut out at the integer position)
                    mx = int(round(mcx)); my = int(round(mcy))
                    if (mx - half >= 0 and my - half >= 0
                            and mx + half + 1 <= W and my + half + 1 <= H):
                        updated[i] = 1
                        a_tmpl[i] = np.ascontiguousarray(
                            curr[my - half:my + half + 1, mx - half:mx + half + 1]
                        )
                        self._a_ring[i] = self._icgn_reference_ring(curr, mx, my, half)
                        template_offset[i] = (mcx - mx, mcy - my)
                        if a_precomp is not None:
                            a_precomp[i] = None   # template updated -> invalidate the precomputation
                        if a_peak_self is not None:
                            a_peak_self[i] = self._reference_peak_maps(
                                a_tmpl[i], curr, mx, my)
            else:
                # Low quality -> keep without updating, fail++. K consecutive -> lost.
                self._a_fail[i] += 1
                if self._a_fail[i] >= K:
                    self._a_lost[i] = True
                    displacements[i] = [np.nan, np.nan]; scores[i] = 0.0
                else:
                    displacements[i] = [a_pos[i, 0] - poi0[i, 0],
                                        a_pos[i, 1] - poi0[i, 1]]
                    scores[i] = zncc
                new_poi[i] = a_pos[i]

        return updated

    # ------------------------------------------------------------------
    # Fixed reference with carried solutions (fixed_reference_carryover)
    # ------------------------------------------------------------------
    def _carry_warp_width(self) -> int:
        """Width of a carried warp: twelve for a quadratic IC-GN, otherwise six."""
        if self.params.subpixel_method == "icgn":
            return icgn_warp_width(self.params.icgn_shape)
        return ICGN_AFFINE_WARP_WIDTH

    def _icgn_settings(self):
        """The engine's IC-GN settings tuple (max_iter, tol, reject, interp, fallback, shape)."""
        return (int(self.params.icgn_max_iter), float(self.params.icgn_conv_tol),
                float(self.params.icgn_reject_zncc), str(self.params.icgn_interp),
                str(self.params.icgn_fallback), str(self.params.icgn_shape))

    def _carryover_initial_guesses(self, global_centres=None):
        """Return each point's start, start kind and integer-search centre.

        Also returns each point's expected ZNCC (NaN when unknown). Kind 1:
        the point's own solution accepted in the previous analysed image. Kind 2: predicted through the displacement gradients of the
        neighbour (among 8) whose previous solution was accepted with the
        highest ZNCC. Kind 3: the point's own older solution when no neighbour
        has a fresh one. Kind 0: no solution yet; the search is centred on the
        grid point, or on the global-motion prediction when that is enabled.
        """
        poi0 = self._poi0.astype(np.float64)
        n = len(poi0)
        rows, cols = self._grid_shape
        warp, score, age = self._carry_warp, self._carry_score, self._carry_age
        width = warp.shape[1]
        init = np.zeros((n, width), dtype=np.float64)
        source = np.zeros(n, dtype=np.int8)
        fresh = age == 0
        init[fresh] = warp[fresh]
        source[fresh] = 1
        for i in np.flatnonzero(~fresh):
            r, c = divmod(int(i), cols)
            best, best_score = -1, -math.inf
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if (dr or dc) and 0 <= rr < rows and 0 <= cc < cols:
                        j = rr * cols + cc
                        if fresh[j] and score[j] > best_score:
                            best, best_score = j, float(score[j])
            if best >= 0:
                dx, dy = poi0[i] - poi0[best]
                if width == ICGN_QUADRATIC_WARP_WIDTH:
                    # A quadratic neighbour predicts the point's displacement,
                    # gradients and second derivatives (shift_quadratic_warp).
                    init[i] = shift_quadratic_warp(warp[best], float(dx), float(dy))
                else:
                    u, v, ux, uy, vx, vy = warp[best]
                    init[i] = (u + ux * dx + uy * dy, v + vx * dx + vy * dy,
                               ux, uy, vx, vy)
                source[i] = 2
            elif age[i] > 0:
                init[i] = warp[i]
                source[i] = 3
        # The four start gradients of a fresh point are the median over the
        # point and its fresh 8-neighbours. A periodic or weak texture can hold
        # IC-GN at a false optimum with large spurious gradients (a 12 px
        # lattice, subset 17: 0.2 at the first image, 1.0 later, ZNCC 0.97);
        # carrying the point's own gradients would keep and grow it, whereas
        # real deformation changes little over one grid step. A quadratic
        # warp's six second derivatives start from the same median.
        if np.any(fresh) and rows * cols == n:
            span = width - 2
            grads = np.where(fresh[:, None], warp[:, 2:width], np.nan).reshape(rows, cols, span)
            padded = np.pad(grads, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
            stack = np.stack([padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
                              for dr in (-1, 0, 1) for dc in (-1, 0, 1)])
            support = np.isfinite(stack).all(axis=-1).sum(axis=0).reshape(-1)
            median = _nanmedian_axis0(stack).reshape(-1, span)
            consensus = fresh & (support >= _MIN_TRACKING_NEIGHBOURS)
            init[consensus, 2:width] = median[consensus]
        # Expected ZNCC: the higher of the point's own fresh score and the
        # median fresh score of its 8 neighbours (at least three of them).
        expected = np.where(fresh, score, np.nan).astype(np.float64)
        if np.any(fresh) and rows * cols == n:
            grid = np.where(fresh, score, np.nan).reshape(rows, cols)
            padded = np.pad(grid, 1, constant_values=np.nan)
            neighbours = np.stack([padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
                                   for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                                   if dr or dc])
            count = np.isfinite(neighbours).sum(axis=0).reshape(-1)
            around = _nanmedian_axis0(neighbours).reshape(-1)
            around[count < _MIN_TRACKING_NEIGHBOURS] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                expected = np.fmax(expected, around)
        centres = poi0 + init[:, :2]
        none = source == 0
        if np.any(none):
            centres[none] = (np.asarray(global_centres, dtype=np.float64)[none]
                             if global_centres is not None else poi0[none])
        return init, source, centres, expected

    def _carryover_provider_matrix(self, curr, init, source, centres, expected, *,
                                   progressive=False):
        """Match every point on the stateful provider; its validated (n, 14) rows.

        The provider receives each start, search centre and the ZNCC below
        which a carried solution is searched as well, and matches the fixed
        reference in the order of _match_carryover_point. The state carries
        the reference part cut by set_reference and this image's per-frame
        arrays. With ``progressive`` (progressive subset reduction as well)
        the provider's match_progressive_carryover matches in the order of
        _match_progressive_carryover_point and returns ``(rows, chain
        record)``.
        """
        with np.errstate(invalid="ignore"):
            research_below = expected - CARRY_RESEARCH_DROP
        state = self._gpu_state_snapshot(
            centres, carry=(init, source != 0, research_below))
        match = (self._zncc_provider.match_progressive_carryover if progressive
                 else self._zncc_provider.match_stateful)
        return match(curr, state=state, frame_index=self._gpu_frame_index,
                     state_epoch=self._gpu_state_epoch)

    def _store_carryover_provider_matrix(self, matrix, displacements, scores, new_poi,
                                         ok, retryable, warp, znc, kind):
        """Store the provider's carry-over rows as the per-row loop of _match_carryover.

        Column 1 found, 4 ZNCC, 5 the carry kind, 6-11 the warp relative to the
        reference grid point and 12 the status. An accepted row gives the
        displacement from float64 centres, as the loop does with
        ``np.float64(poi0) + u``; a rejected row is NaN with score 0 and is
        retried unless its status is final (_CARRY_GPU_FINAL_STATUSES). The
        same float64 and float32 casts, without a loop over the points.
        A quadratic IC-GN appends the six second derivatives as columns 14-19
        (``warp`` then has twelve columns).
        """
        poi0 = self._poi0
        n = len(poi0)
        matrix = np.asarray(matrix)
        width = 14 + (warp.shape[1] - ICGN_AFFINE_WARP_WIDTH)
        if matrix.shape != (n, width) or not np.array_equal(matrix[:, 0], np.arange(n)):
            raise RuntimeError("GPU carry-over rows do not follow the grid")
        accepted = matrix[:, 1] != 0.0
        rejected = ~accepted
        status = matrix[:, 12].astype(np.int64)
        final = np.fromiter(sorted(_CARRY_GPU_FINAL_STATUSES), dtype=np.int64)
        retryable[:] = accepted | ~np.isin(status, final)
        cx = poi0[:, 0].astype(np.float64) + matrix[:, 6]
        cy = poi0[:, 1].astype(np.float64) + matrix[:, 7]
        displacements[accepted] = np.column_stack((cx - poi0[:, 0], cy - poi0[:, 1]))[accepted]
        new_poi[accepted] = np.column_stack((cx, cy))[accepted]
        scores[accepted] = matrix[accepted, 4]
        ok[accepted] = True
        warp[accepted, :6] = matrix[accepted, 6:12]
        if width > 14:
            warp[accepted, 6:] = matrix[accepted, 14:width]
        znc[accepted] = matrix[accepted, 4]
        kind[accepted] = matrix[accepted, 5].astype(np.int8)
        displacements[rejected] = np.nan
        scores[rejected] = 0.0

    def _match_carryover(self, curr, displacements, scores, new_poi, half, ss,
                         global_centres=None, progressive_out=None):
        """Match every point from its carried start; return affine gradients.

        1. Each point is solved by _match_carryover_point (in parallel), or
           by a stateful GPU provider in the same order
           (_carryover_provider_matrix); a start that fails or loses
           correlation is searched again there. Steps 2-6 run here for both.
           On the GPU route the current image's IC-GN coefficients are
           computed in a thread while the provider matches, and the CPU
           re-solves of steps 3 and 4 may run in the review processes
           (_carry_review_resolver); the results are the same.
           With progressive subset reduction (``progressive_out``, a dict),
           _match_progressive_carryover_point solves each point on the
           subset threads instead, or the provider's
           match_progressive_carryover in the same order; its chain record
           then gives the selected sizes and diagnostics
           (_progressive_carryover_chain_summary). With IC-GN every point
           runs the progressive chain around its predicted position first,
           matching templates warped by its start's gradients, and its final
           IC-GN is the point's value; with Parabola/Gaussian the search
           again becomes that chain, with plain templates.
        2. A solution whose step from its start differs from its grid
           neighbours' by more than _tracking_jump_limit is withdrawn: the
           start or the search can lock onto another texture match, which the
           ZNCC gate alone cannot reject. Parabola/Gaussian search it again
           next to the neighbours' prediction.
        3. With IC-GN, withdrawn and failed points are re-solved from accepted
           neighbours (the neighbour-seeded retry, its 2 px prediction gate).
        4. With IC-GN, a solution more than CARRY_NEIGHBOUR_DEV from the median
           of its accepted neighbours' predictions is solved again from that
           median, and the higher ZNCC is kept (_carryover_neighbour_check).
        5. With IC-GN and progressive subset reduction, a solution that does
           not continue the point's own previous solution and that anchored
           neighbours do not confirm is withdrawn and left missing
           (_carryover_trust_review).
        6. Accepted solutions become the next image's starts. A failed point
           keeps its last accepted solution and is next started from a fresh
           neighbour first; nothing is ever marked lost.
        """
        poi0 = self._poi0
        n = len(poi0)
        sr = int(self.params.search_range)
        H, W = curr.shape
        spm = self.params.subpixel_method
        use_icgn = spm == "icgn"
        icgn = self._icgn_settings() if use_icgn else None
        init, source, centres, expected = self._carryover_initial_guesses(global_centres)
        outcomes = None
        matrix = None
        chain = None
        preparation = None
        resolver = None
        if self._zncc_provider is not None:
            # The provider matches every point. The review below solves only
            # the points it withdraws or questions on the CPU. Their IC-GN
            # needs the current image's B-spline coefficients, computed in a
            # thread while the provider matches; invariants are computed only
            # for such points. An explicit provider owns the batch, so no
            # subset pool is created; the review's CPU re-solves may run in
            # the review processes instead (_carry_review_resolver). With
            # progressive reduction the provider also runs every point's
            # chain and returns its chain record
            # (_validate_zncc_provider_configuration requires the provider's
            # supports_progressive_carryover).
            if use_icgn:
                preparation = _CarryoverFramePreparation(curr, icgn[3])
            try:
                if progressive_out is not None:
                    matrix, chain = self._carryover_provider_matrix(
                        curr, init, source, centres, expected, progressive=True)
                    chain = np.asarray(chain)
                    if chain.shape != (n, 6) or chain.dtype.kind not in "iu":
                        raise RuntimeError("GPU progressive chain record does not follow the grid")
                else:
                    matrix = self._carryover_provider_matrix(curr, init, source, centres, expected)
            except BaseException:
                if preparation is not None:
                    preparation.join()
                raise
            rows = None
            curr_f32 = preparation.result if use_icgn else None
            if use_icgn and self._carry_cpu_invariants is None:
                self._carry_cpu_invariants = _PointInvariants(
                    self._ref, poi0, half, ss, str(self.params.icgn_shape))
            icgn_pre = self._carry_cpu_invariants if use_icgn else None
            pool = None
            if use_icgn:
                resolver = self._carry_review_resolver(icgn_pre, half, H, W, icgn)
        elif progressive_out is not None:
            # Both features. The point processes hold only _match_carryover_point,
            # so the subset threads (or this thread) match every point.
            curr_f32 = (OpenCVBackend._icgn_prepare_frame(curr, icgn[3])
                        if use_icgn else None)
            icgn_pre = (self._fixed_reference_icgn_cache(self._ref, poi0, half, ss)
                        if use_icgn else None)
            context = {
                "poi0": poi0, "ref_arr": self._ref, "curr": curr,
                "curr_f32": curr_f32, "half": half, "ss": ss, "sr": sr,
                "H": H, "W": W, "spm": spm, "icgn": icgn, "icgn_pre": icgn_pre,
                "init_warp": init, "init_source": source, "search_centres": centres,
                "expected_score": expected,
                "progressive": (
                    tuple(int(size) for size in self._progressive_config.subset_sequence(ss)),
                    tuple(int(radius) for radius in self._progressive_config.refine_search_radii)),
            }
            pool = self._get_pool()
            if pool is None or n < 32:
                matched = [_match_progressive_carryover_point(i, context) for i in range(n)]
            else:
                n_chunks = min(n, max(1, self._n_workers * 4))
                bounds = np.linspace(0, n, n_chunks + 1).astype(int)
                ranges = [(int(bounds[c]), int(bounds[c + 1]))
                          for c in range(n_chunks) if bounds[c + 1] > bounds[c]]

                def _progressive_chunk(rng):
                    lo, hi = rng
                    return [_match_progressive_carryover_point(i, context)
                            for i in range(lo, hi)]

                matched = []
                for out in pool.map(_progressive_chunk, ranges):
                    matched.extend(out)
            rows = [row for row, _outcome in matched]
            outcomes = [outcome for _row, outcome in matched]
        else:
            curr_f32 = (OpenCVBackend._icgn_prepare_frame(curr, icgn[3])
                        if use_icgn else None)
            # Point processes keep their own invariants; the parent cache would
            # only duplicate them.
            icgn_pre = (self._fixed_reference_icgn_cache(self._ref, poi0, half, ss)
                        if use_icgn and self._cpu_point_executor is None else None)
            context = {
                "poi0": poi0, "ref_arr": self._ref, "curr": curr,
                "curr_f32": curr_f32, "half": half, "ss": ss, "sr": sr,
                "H": H, "W": W, "spm": spm, "icgn": icgn, "icgn_pre": icgn_pre,
                "init_warp": init, "init_source": source, "search_centres": centres,
                "expected_score": expected,
            }
            rows = self._match_cpu_points("carryover", context)
            if rows is None:
                pool = self._get_pool()
                if pool is None or n < 32:
                    rows = [_match_carryover_point(i, context) for i in range(n)]
                else:
                    n_chunks = min(n, max(1, self._n_workers * 4))
                    bounds = np.linspace(0, n, n_chunks + 1).astype(int)
                    ranges = [(int(bounds[c]), int(bounds[c + 1]))
                              for c in range(n_chunks) if bounds[c + 1] > bounds[c]]

                    def _chunk(rng):
                        lo, hi = rng
                        return [_match_carryover_point(i, context) for i in range(lo, hi)]

                    rows = []
                    for out in pool.map(_chunk, ranges):
                        rows.extend(out)
            pool = self._get_pool()
        self._check_cpu_point_cancellation()

        ok = np.zeros(n, dtype=bool)
        retryable = np.ones(n, dtype=bool)
        # (u, v, four gradients), with the quadratic shape six second
        # derivatives more (the tail of each row; see _carry_row_tail).
        warp = np.full((n, self._carry_warp.shape[1]), np.nan, dtype=np.float64)
        znc = np.zeros(n, dtype=np.float64)
        kind = np.zeros(n, dtype=np.int8)
        if matrix is not None:
            self._store_carryover_provider_matrix(
                matrix, displacements, scores, new_poi, ok, retryable, warp, znc, kind)
            if chain is not None:
                # A chain whose final IC-GN was rejected and left the point
                # missing: as on the CPU, the neighbour-seeded retry may solve
                # it unless its target template is degenerate (flag 8). The
                # rejected refinement's status describes the subset the chain
                # selected (converged below the ZNCC gate, or a degenerate
                # larger template), not the target template.
                rejected = (np.asarray(matrix)[:, 1] == 0.0) & (chain[:, 0] == 1) & (chain[:, 1] > 0)
                retryable[rejected] = (chain[rejected, 5] & _CHAIN_RETRYABLE) != 0
            rows = ()
        for row in rows:
            (i, accepted, may_retry, u, v, ux, uy, vx, vy, zncc, how) = row[:11]
            retryable[i] = bool(may_retry)
            if accepted:
                # NumPy float64 centres keep the float32 displacement the
                # rounded float64 difference, as on the fixed-reference path.
                cx = np.float64(poi0[i, 0]) + u
                cy = np.float64(poi0[i, 1]) + v
                displacements[i] = [cx - poi0[i, 0], cy - poi0[i, 1]]
                new_poi[i] = [cx, cy]
                scores[i] = float(zncc)
                ok[i] = True
                warp[i] = (u, v, ux, uy, vx, vy) + tuple(row[11:17])
                znc[i] = float(zncc)
                kind[i] = how
            else:
                displacements[i] = [np.nan, np.nan]
                scores[i] = 0.0

        steps = np.where(ok[:, None], warp[:, :2] - (centres - poi0), np.nan)
        flagged = np.zeros(n, dtype=bool)
        found = self._detect_tracking_jumps(steps)
        if found is not None:
            flagged, neighbour_steps = found
            ok[flagged] = False
            retryable[flagged] = True
            warp[flagged] = np.nan
            znc[flagged] = 0.0
            kind[flagged] = CARRY_FAILED
            displacements[flagged] = [np.nan, np.nan]
            scores[flagged] = 0.0
            new_poi[flagged] = self._poi[flagged]
            if not use_icgn:
                limit = self._tracking_jump_limit()
                radius = max(1, int(math.ceil(limit)))
                for i in np.flatnonzero(flagged):
                    if not np.all(np.isfinite(neighbour_steps[i])):
                        continue
                    px, py = centres[i] + neighbour_steps[i]
                    out = self._tplmatch_one(
                        int(i), float(poi0[i, 0]), float(poi0[i, 1]),
                        float(px), float(py), self._ref, curr, half, ss,
                        radius, H, W, spm, None, None, None)
                    if (out is None or not math.isfinite(out[3])
                            or abs(out[3] - px) > limit or abs(out[4] - py) > limit):
                        continue
                    cx = np.float64(poi0[i, 0]) + out[1]
                    cy = np.float64(poi0[i, 1]) + out[2]
                    displacements[i] = [cx - poi0[i, 0], cy - poi0[i, 1]]
                    new_poi[i] = [cx, cy]
                    scores[i] = float(out[5])
                    ok[i] = True
                    warp[i] = (float(out[1]), float(out[2]), 0.0, 0.0, 0.0, 0.0)
                    znc[i] = float(out[5])
                    kind[i] = CARRY_PEAK_FIT

        if use_icgn and bool(getattr(self.params, "icgn_seed_retry", False)):
            self._icgn_neighbour_retry_rounds(
                curr_f32=curr_f32, ref_arr=self._ref, poi0=poi0,
                icgn_pre=icgn_pre, half=half, ss=ss, H=H, W=W, icgn=icgn,
                ok=ok, retryable=retryable, warp=warp, znc=znc,
                displacements=displacements, new_poi=new_poi, scores=scores,
                pool=pool, affine_grads=None, resolver=resolver,
            )
        neighbour_replaced = 0
        if use_icgn:
            neighbour_replaced = self._carryover_neighbour_check(
                curr_f32=curr_f32, poi0=poi0, icgn_pre=icgn_pre, half=half,
                ss=ss, H=H, W=W, icgn=icgn, ok=ok, warp=warp, znc=znc,
                kind=kind, displacements=displacements, new_poi=new_poi,
                scores=scores, pool=pool, resolver=resolver,
            )
        # The trust review runs only in the combined path with IC-GN, and only
        # then is its count recorded, so the other carry-over records keep
        # their keys.
        trust_withdrawn = None
        if use_icgn and progressive_out is not None:
            trust_withdrawn = self._carryover_trust_review(
                init=init, source=source, ok=ok, warp=warp, znc=znc, kind=kind,
                displacements=displacements, new_poi=new_poi, scores=scores)
        if preparation is not None:
            preparation.join()

        affine_grads = None
        if use_icgn and icgn[4] == "nan":
            affine_grads = np.full((n, 4), np.nan, dtype=np.float64)
            affine_grads[ok] = warp[ok, 2:6]

        had_solution = self._carry_age >= 0
        self._carry_age[~ok & had_solution] += 1
        self._carry_age[ok] = 0
        self._carry_warp[ok] = warp[ok]
        self._carry_score[ok] = znc[ok]

        counts = {
            "frames": 1,
            "points": int(n),
            "from_start": int(np.count_nonzero(ok & (kind == CARRY_FROM_START))),
            "from_search": int(np.count_nonzero(ok & (kind == CARRY_FROM_SEARCH))),
            "peak_fit": int(np.count_nonzero(
                ok & ((kind == CARRY_PEAK_FIT) | (kind == CARRY_FALLBACK_FIT)))),
            "from_neighbour": int(np.count_nonzero(ok & (kind == CARRY_FAILED))),
            "review_withdrawn": int(np.count_nonzero(flagged)),
            "review_resolved": int(np.count_nonzero(flagged & ok)),
            "neighbour_check_replaced": int(neighbour_replaced),
            "failed": int(np.count_nonzero(~ok)),
        }
        if trust_withdrawn is not None:
            counts["trust_withdrawn"] = int(trust_withdrawn)
        if outcomes is not None or chain is not None:
            from_chain = ok & ((kind == CARRY_FROM_PROGRESSIVE)
                               | (kind == CARRY_PROGRESSIVE_FALLBACK_FIT))
            counts["from_progressive"] = int(np.count_nonzero(from_chain))
            if chain is not None:
                summary = self._progressive_carryover_chain_summary(
                    chain, ok, from_chain, ss, use_icgn,
                    self._progressive_config.subset_sequence(ss))
            else:
                summary = self._progressive_carryover_summary(
                    rows, outcomes, ok, from_chain, ss, use_icgn)
            progressive_out.update(summary)
        self.last_carryover_diagnostics = dict(counts)
        for key, value in counts.items():
            self._carryover_record[key] = self._carryover_record.get(key, 0) + value
        return affine_grads

    @staticmethod
    def _progressive_carryover_summary(rows, outcomes, ok, from_chain, ss, use_icgn):
        """Selected subset sizes and progressive diagnostics of a combined image.

        A point keeps the size its chain selected while its final value is the
        chain's (``from_chain``); any other final value is a target-size
        solution, and a point without one is 0. The diagnostics count over the
        points that ran the chain, with the keys of progressive reduction
        alone, plus the points that did not run it
        (``carryover_start_count``: with IC-GN the points whose target subset
        leaves the image, with Parabola/Gaussian the points whose search from
        their start succeeded) and the chain's points
        (``progressive_attempt_count``).
        """
        n = len(ok)
        selected = np.zeros(n, dtype=np.uint32)
        chained = []
        for row, outcome in zip(rows, outcomes):
            if outcome is None:
                continue
            i = int(row[0])
            chained.append((i, outcome))
            if outcome.match.selected_subset_size is not None:
                selected[i] = np.uint32(outcome.match.selected_subset_size)
        sizes = np.zeros(n, dtype=np.uint32)
        sizes[ok] = np.uint32(ss)
        sizes[from_chain] = selected[from_chain]
        target_successful = sum(bool(o.match.success) for _i, o in chained)
        retained_larger = sum(
            bool(not o.match.success and o.match.selected_subset_size is not None)
            for _i, o in chained)
        fallback_reasons: Dict[str, int] = {}
        fallback_successful = 0
        for i, outcome in chained:
            if outcome.match.success or outcome.match.selected_subset_size is not None:
                continue
            reason = outcome.match.status
            fallback_reasons[reason] = fallback_reasons.get(reason, 0) + 1
            fallback_successful += int(bool(ok[i]))
        progressive_successful = target_successful + retained_larger
        fallback_count = len(chained) - progressive_successful
        diagnostics: Dict[str, Any] = {
            "point_count": int(n),
            "carryover_start_count": int(n - len(chained)),
            "progressive_attempt_count": int(len(chained)),
            "progressive_success_count": int(progressive_successful),
            "target_subset_success_count": int(target_successful),
            "intermediate_subset_return_count": int(retained_larger),
            "single_pass_fallback_count": int(fallback_count),
            "single_pass_fallback_success_count": int(fallback_successful),
            "single_pass_fallback_failure_count": int(fallback_count - fallback_successful),
            "boundary_expansion_count": int(sum(
                int(o.match.boundary_expansion_count) for _i, o in chained)),
            "fallback_reasons": fallback_reasons,
        }
        if use_icgn:
            diagnostics.update({
                "icgn_refinement_attempt_count": int(sum(
                    bool(o.icgn_attempted) for _i, o in chained)),
                "icgn_refinement_success_count": int(sum(
                    bool(o.icgn_accepted) for _i, o in chained)),
                "icgn_refinement_retained_count": int(sum(
                    bool(o.retained) for _i, o in chained)),
            })
        return {"subset_size": sizes, "diagnostics": diagnostics}

    @staticmethod
    def _progressive_carryover_chain_summary(chain, ok, from_chain, ss, use_icgn, sequence):
        """_progressive_carryover_summary counted from a provider's chain record.

        ``chain`` has one row per point (chain ran, selected subset size,
        target reached, stop reason code, boundary expansions, IC-GN flags;
        see _CHAIN_STOP_REASONS) and ``sequence`` is the subset sequence. The
        counts come from these arrays, without a _ChainOutcome per point; the
        result equals _progressive_carryover_summary of the same chains,
        including the order of ``fallback_reasons`` (first point first) and
        the statuses of progressive_dic.match_progressive_point.
        """
        chain = np.asarray(chain)
        n = len(ok)
        ran = chain[:, 0] == 1
        selected = np.where(ran, chain[:, 1], 0).astype(np.uint32)
        sizes = np.zeros(n, dtype=np.uint32)
        sizes[ok] = np.uint32(ss)
        sizes[from_chain] = selected[from_chain]
        reached = ran & (chain[:, 2] == 1)
        retained_larger = ran & ~reached & (selected > 0)
        first_failed = np.flatnonzero(ran & (selected == 0))
        fallback_reasons: Dict[str, int] = {}
        if first_failed.size:
            codes = chain[first_failed, 3].astype(np.int64)
            unique, first = np.unique(codes, return_index=True)
            for code in unique[np.argsort(first, kind="stable")]:
                status = f"subset_{int(sequence[0])}:{_CHAIN_STOP_REASONS[int(code)]}"
                fallback_reasons[status] = int(np.count_nonzero(codes == code))
        chained = int(np.count_nonzero(ran))
        target_successful = int(np.count_nonzero(reached))
        larger = int(np.count_nonzero(retained_larger))
        fallback_successful = int(np.count_nonzero(ok[first_failed]))
        progressive_successful = target_successful + larger
        fallback_count = chained - progressive_successful
        diagnostics: Dict[str, Any] = {
            "point_count": int(n),
            "carryover_start_count": int(n - chained),
            "progressive_attempt_count": chained,
            "progressive_success_count": int(progressive_successful),
            "target_subset_success_count": target_successful,
            "intermediate_subset_return_count": larger,
            "single_pass_fallback_count": int(fallback_count),
            "single_pass_fallback_success_count": fallback_successful,
            "single_pass_fallback_failure_count": int(fallback_count - fallback_successful),
            "boundary_expansion_count": int(chain[ran, 4].astype(np.int64).sum()),
            "fallback_reasons": fallback_reasons,
        }
        if use_icgn:
            flags = chain[:, 5].astype(np.int64)
            diagnostics.update({
                "icgn_refinement_attempt_count": int(np.count_nonzero(
                    ran & ((flags & _CHAIN_ICGN_ATTEMPTED) != 0))),
                "icgn_refinement_success_count": int(np.count_nonzero(
                    ran & ((flags & _CHAIN_ICGN_ACCEPTED) != 0))),
                "icgn_refinement_retained_count": int(np.count_nonzero(
                    ran & ((flags & _CHAIN_RETAINED) != 0))),
            })
        return {"subset_size": sizes, "diagnostics": diagnostics}

    def _fixed_reference_icgn_cache(self, ref_arr, poi0, half, ss):
        """Return the cross-frame fixed-reference IC-GN invariants, or None.

        With a fixed reference the template centre stays at poi0 and the
        reference image is unchanged, so the SD image and inverse Hessian are
        identical in every frame. They are computed for every subset on the
        first frame and reused (numerically identical to recomputing them).
        None means the cache exceeds its memory budget; the match routines
        then compute the same invariants per point.
        """
        n = len(poi0)
        from .hardware import (
            icgn_reference_cache_bytes, icgn_reference_cache_limit_bytes,
        )
        cache_fits = (
            icgn_reference_cache_bytes(n, ss, str(self.params.icgn_shape))
            <= icgn_reference_cache_limit_bytes()
        )
        shape = str(self.params.icgn_shape)
        if not cache_fits:
            # The same invariants can be computed per point by the
            # existing match routines. This changes runtime only, not
            # the image/grid/solver or the precision of any result.
            self._icgn_precomp = None
        elif (self._icgn_precomp is None or len(self._icgn_precomp) != n
              or getattr(self, "_icgn_precomp_shape", ICGN_SHAPE_AFFINE) != shape):
            pre: List = []
            self._icgn_precomp_shape = shape
            try:
                for j in range(n):
                    tx = int(round(float(poi0[j, 0])))
                    ty = int(round(float(poi0[j, 1])))
                    pre.append(self._icgn_precompute_at(ref_arr, tx, ty, ss, *_shape_args(shape)))
            except MemoryError:
                pre.clear()
                self._icgn_precomp = None
                logger.warning("Reference cache allocation failed; recomputing per point")
            else:
                self._icgn_precomp = pre
        return self._icgn_precomp

    # ------------------------------------------------------------------
    # Single-subset processing (the pure-function part called from worker threads)
    # ------------------------------------------------------------------
    # Passing state through local variables gives ThreadPoolExecutor.map()
    # a clean interface. The return value is
    #   (i, du, dv, cx, cy, score)  or  None (skipped, out of bounds)
    @staticmethod
    def _tplmatch_one(
        i: int,
        tpx: float, tpy: float,
        spx: float, spy: float,
        ref: np.ndarray, curr: np.ndarray,
        half: int, ss: int, sr: int,
        H: int, W: int,
        subpixel_method: str = "parabola",
        curr_f32: Optional[np.ndarray] = None,
        icgn: Optional[Tuple[Any, ...]] = None,
        icgn_precomp=None,
        correct_reference_bias: bool = False,
    ) -> Optional[Tuple[int, float, float, float, float, float]]:
        # NOTE: Separates the template center (tpx,tpy in ref) from the
        # search center (spx,spy in curr). Under global motion compensation,
        # the template follows the reference policy while image tracking
        # predicts each search centre, retaining a small local search window.
        offset_affine = None
        quad = None
        fitted_method = subpixel_method
        tx, ty = int(round(tpx)), int(round(tpy))   # template center (ref)
        sx, sy = int(round(spx)), int(round(spy))   # search center (curr)
        tmpl = ref[ty - half: ty + half + 1, tx - half: tx + half + 1]
        if tmpl.shape != (ss, ss):
            return None
        sy0 = max(0, sy - half - sr)
        sy1 = min(H, sy + half + sr + 1)
        sx0 = max(0, sx - half - sr)
        sx1 = min(W, sx + half + sr + 1)
        patch = curr[sy0:sy1, sx0:sx1]
        if patch.shape[0] < tmpl.shape[0] or patch.shape[1] < tmpl.shape[1]:
            return None
        res = cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if OpenCVBackend._peak_on_response_boundary(
            res,
            max_loc,
            image_clipped_left=(sx - half - sr < 0),
            image_clipped_right=(sx + half + sr + 1 > W),
            image_clipped_top=(sy - half - sr < 0),
            image_clipped_bottom=(sy + half + sr + 1 > H),
        ):
            return (i, float("nan"), float("nan"),
                    float("nan"), float("nan"), float("nan"))
        # Refine the integer peak with an IC-GN warp. A usable final warp must
        # meet the ZNCC gate, must not fold the subset and must stay within
        # ICGN_PEAK_MOVE_LIMIT of the peak; strict early convergence is not
        # required. Rejections remain missing or use a parabolic estimate, per fallback.
        if subpixel_method == "icgn" and icgn is not None and curr_f32 is not None:
            # NOTE: With a fixed reference, the template does not change
            # between frames, so the caller can pass in a cached (read-only)
            # precomputation. Computed on the spot if none is provided.
            precomp = (icgn_precomp if icgn_precomp is not None
                       else OpenCVBackend._icgn_precompute_at(
                           ref, tx, ty, ss, *_shape_args(icgn_settings_shape(icgn))))
            x0 = sx0 + max_loc[0] + half
            y0 = sy0 + max_loc[1] + half
            quad = [] if icgn_shape_is_quadratic(icgn_settings_shape(icgn)) else None
            start = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            u, v, _ux, _uy, _vx, _vy, zncc_i, conv = OpenCVBackend._icgn_refine(
                precomp, curr_f32, float(x0), float(y0),
                start,
                icgn[0], icgn[1], icgn[3], **_quad_kw(quad),
            )
            # The refinement starts at the integer peak; leaving it means
            # another match than the one the search chose.
            conv = conv and not _icgn_moved_from_start(u, v, start)
            if conv and zncc_i >= icgn[2]:
                cx_f = x0 + u
                cy_f = y0 + v
                max_val = float(zncc_i)
                offset_affine = (_ux, _uy, _vx, _vy)
            elif icgn[4] == "parabola":
                fitted_method = "parabola"
            else:
                # Rejected points remain missing. Optional downstream
                # correction can estimate replacements; the consumer keeps
                # these invalid coordinates out of the tracking state.
                return (i, float("nan"), float("nan"),
                        float("nan"), float("nan"), 0.0)
        if correct_reference_bias and offset_affine is None:
            peak_x, peak_y = sx0 + max_loc[0] + half, sy0 + max_loc[1] + half
            # The optional sequential IC-GN/parabola fallback retains only
            # the measured self-correlation bias subtraction.
            self_maps = OpenCVBackend._reference_peak_maps(tmpl, ref, tx, ty)
            dx_sub, dy_sub = OpenCVBackend._reference_corrected_offset(
                tmpl, curr, peak_x, peak_y, fitted_method, self_maps)
            cx_f, cy_f = peak_x + dx_sub, peak_y + dy_sub
        elif offset_affine is None:
            # Fixed reference and the uncorrected IC-GN fallback retain the
            # original peak fit. Updated references already supplied both
            # offsets above, so avoid computing a discarded fit first.
            dx_sub, dy_sub = OpenCVBackend._subpixel_offset(
                res, max_loc[0], max_loc[1], fitted_method
            )
            rh, rw = res.shape
            mx, my = max_loc
            if mx == 0 and sx - half - sr < 0 and rw >= 2:
                dx_sub = OpenCVBackend._image_edge_axis_offset(
                    curr, tmpl, sx0 + mx, sy0 + my, 0, -1, fitted_method)
            elif mx == rw - 1 and sx + half + sr + 1 > W and rw >= 2:
                dx_sub = OpenCVBackend._image_edge_axis_offset(
                    curr, tmpl, sx0 + mx, sy0 + my, 0, 1, fitted_method)
            if my == 0 and sy - half - sr < 0 and rh >= 2:
                dy_sub = OpenCVBackend._image_edge_axis_offset(
                    curr, tmpl, sx0 + mx, sy0 + my, 1, -1, fitted_method)
            elif my == rh - 1 and sy + half + sr + 1 > H and rh >= 2:
                dy_sub = OpenCVBackend._image_edge_axis_offset(
                    curr, tmpl, sx0 + mx, sy0 + my, 1, 1, fitted_method)
            cx_f = sx0 + (max_loc[0] + dx_sub) + half
            cy_f = sy0 + (max_loc[1] + dy_sub) + half
        # NOTE: The template is cropped at the integer centre (tx, ty), while
        # (tpx, tpy) may be fractional. cx_f is where that integer-centred
        # pattern was found. Preserve the fractional material-point offset;
        # an accepted affine warp also stretches/rotates that offset.
        # Returning cx_f directly would round poi every frame
        # under update_reference=True and discard the accumulated subpixel
        # displacement. For a fixed integer reference centre
        # (update_reference=False), tpx == tx and this reduces to cx_f.
        new_cx = tpx + (cx_f - tx)
        new_cy = tpy + (cy_f - ty)
        if offset_affine is not None:
            # Transport the tracked material point inside the integer crop
            # with the accepted affine warp, rather than translation alone.
            ox, oy = tpx - tx, tpy - ty
            ux, uy, vx, vy = offset_affine
            new_cx += ux * ox + uy * oy
            new_cy += vx * ox + vy * oy
            if quad:
                # The quadratic warp also bends that offset.
                uxx, uxy, uyy, vxx, vxy, vyy = quad
                new_cx += 0.5 * uxx * ox * ox + uxy * ox * oy + 0.5 * uyy * oy * oy
                new_cy += 0.5 * vxx * ox * ox + vxy * ox * oy + 0.5 * vyy * oy * oy
        return (i, new_cx - tpx, new_cy - tpy, new_cx, new_cy, float(max_val))

    @staticmethod
    def _progressive_icgn_refine_one(
        tpx: float,
        tpy: float,
        ref: np.ndarray,
        curr_f32: np.ndarray,
        subset_size: int,
        seed_displacement_xy: Tuple[float, float],
        icgn: Tuple[Any, ...],
        icgn_precomp=None,
    ) -> Optional[Tuple[float, float, float]]:
        """Refine one completed progressive match with IC-GN exactly once.

        The progressive chain has already selected both a displacement and the
        actual subset size used at this point.  Its displacement is supplied as
        IC-GN's initial translation; the refinement is rejected when it moves
        farther from it than ICGN_PEAK_MOVE_LIMIT along x or y (a start
        matched in this image, _icgn_moved_from_start), and no
        neighbour-derived seed is applied.  A rejected refinement returns
        ``None`` so the caller can retain the successful progressive result,
        independently of the ordinary ``icgn_fallback`` policy.
        """
        tx, ty = int(round(tpx)), int(round(tpy))
        ss = int(subset_size)
        half = ss // 2
        template = ref[ty - half:ty + half + 1, tx - half:tx + half + 1]
        if template.shape != (ss, ss):
            return None
        precomp = (
            icgn_precomp
            if icgn_precomp is not None
            else OpenCVBackend._icgn_precompute_at(
                ref, tx, ty, ss, *_shape_args(icgn_settings_shape(icgn)))
        )
        seed_u, seed_v = (float(value) for value in seed_displacement_xy)
        start = (seed_u, 0.0, 0.0, seed_v, 0.0, 0.0)
        u, v, _ux, _uy, _vx, _vy, zncc, usable = (
            OpenCVBackend._icgn_refine(
                precomp,
                curr_f32,
                float(tx),
                float(ty),
                start,
                icgn[0],
                icgn[1],
                icgn[3],
            )
        )
        if not (
            usable
            and not _icgn_moved_from_start(u, v, start)
            and math.isfinite(u)
            and math.isfinite(v)
            and math.isfinite(zncc)
            and zncc >= icgn[2]
        ):
            return None
        return float(u), float(v), float(zncc)

    @staticmethod
    def _progressive_icgn_refine_warp(
        tpx: float,
        tpy: float,
        ref: np.ndarray,
        curr_f32: np.ndarray,
        subset_size: int,
        seed_displacement_xy: Tuple[float, float],
        icgn: Tuple[Any, ...],
        icgn_precomp=None,
        gradient_init: Optional[Tuple[float, float, float, float]] = None,
    ) -> Optional[Tuple[float, float, float, float, float, float, float]]:
        """Refine a progressive match once with IC-GN and return the whole warp.

        Uses the subset, warp origin (the grid point) and initial translation
        of _progressive_icgn_refine_one; the four displacement gradients start
        from ``gradient_init`` (du/dx, du/dy, dv/dx, dv/dy; zero when None).
        Returns ``(u, v, du/dx, du/dy, dv/dx, dv/dy, zncc)`` with ``u, v``
        relative to the grid point, or None when the template leaves the
        image, the refinement fails the IC-GN gate, or it moved farther than
        ICGN_PEAK_MOVE_LIMIT along x or y from the progressive match (a start
        matched in this image, _icgn_moved_from_start). The combined carry-over
        path carries these six values to the next image. With the quadratic
        shape function, ``gradient_init`` may add the six second derivatives
        and the tuple ends with the refined ones.
        """
        tx, ty = int(round(tpx)), int(round(tpy))
        ss = int(subset_size)
        half = ss // 2
        template = ref[ty - half:ty + half + 1, tx - half:tx + half + 1]
        if template.shape != (ss, ss):
            return None
        quadratic = icgn_shape_is_quadratic(icgn_settings_shape(icgn))
        precomp = (
            icgn_precomp
            if icgn_precomp is not None
            else OpenCVBackend._icgn_precompute_at(
                ref, tx, ty, ss, *_shape_args(icgn_settings_shape(icgn)))
        )
        if precomp is None:
            return None
        seed_u, seed_v = (float(value) for value in seed_displacement_xy)
        if gradient_init is None:
            p_init = (seed_u, 0.0, 0.0, seed_v, 0.0, 0.0)
        else:
            gx_u, gy_u, gx_v, gy_v = (float(value) for value in tuple(gradient_init)[:4])
            p_init = (seed_u, gx_u, gy_u, seed_v, gx_v, gy_v)
            if quadratic:
                p_init += tuple(float(value) for value in tuple(gradient_init)[4:10])
        quad = [] if quadratic else None
        u, v, ux, uy, vx, vy, zncc, usable = OpenCVBackend._icgn_refine(
            precomp, curr_f32, float(tx), float(ty), p_init,
            icgn[0], icgn[1], icgn[3], **_quad_kw(quad))
        if not (usable and zncc >= icgn[2]
                and not _icgn_moved_from_start(u, v, p_init)
                and all(math.isfinite(q) for q in (u, v, ux, uy, vx, vy, zncc))
                and all(math.isfinite(q) for q in (quad or ()))):
            return None
        return (float(u), float(v), float(ux), float(uy), float(vx),
                float(vy), float(zncc)) + tuple(float(q) for q in (quad or ()))

    # ------------------------------------------------------------------
    # NOTE: Where the neighbor-seeded retry runs (IC-GN only)
    # ------------------------------------------------------------------
    # NOTE: The seed retry needs subpixel_method='icgn' and icgn_seed_retry. It runs on
    #       a fixed reference (update_reference=False, adaptive_reference=False): on the
    #       plain path only without GMC and progressive reduction and with icgn_fallback='nan';
    #       on the carry-over path with or without GMC. The adaptive-reference path does
    #       not use it.
    #       The GPU IC-GN path runs the same retry in its worker.
    @staticmethod
    def _icgn_candidate_switch(
        res, max_loc, max_val, sx0, sy0, half, H, W, clipped,
        precomp, curr_f32, icgn, first_zncc,
        p_init=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ) -> Tuple[int, Optional[Tuple[int, int, float, float, float, float, float, float, float]]]:
        """Refine competing peaks only after rank 1 passed its acceptance gate.

        Return state 0 (not triggered), 1 (rank 1 retained), or 2 (switched),
        and the winning integer centre plus refinement only for state 2.
        All score comparisons use Python floats, preserving float64 arithmetic.
        Every candidate starts from ``p_init``, the start used for rank 1.
        With a quadratic precomp the winner ends with its six second derivatives.
        """
        mx, my = int(max_loc[0]), int(max_loc[1])
        r = ICGN_CANDIDATE_EXCLUSION_RADIUS
        masked = res.copy()
        masked[max(0, my - r): my + r + 1,
               max(0, mx - r): mx + r + 1] = -np.inf
        finite = np.isfinite(masked)
        if not np.any(finite):
            return 0, None
        upper = float(masked[finite].max())
        bound = float(max_val) - ICGN_CANDIDATE_TRIGGER_DELTA
        if upper < bound:
            return 0, None

        # Import lazily: rematch also uses the engine's refinement routines.
        from .correlation_rematch import _distinct_peaks
        peaks = _distinct_peaks(res, limit=ICGN_CANDIDATE_LIMIT)
        candidates = [(x, y) for x, y in peaks
                      if max(abs(x - mx), abs(y - my)) > r][
                          :ICGN_CANDIDATE_LIMIT - 1]
        if not candidates:
            return 0, None
        second = float(res[candidates[0][1], candidates[0][0]])
        if second < bound:
            return 0, None

        best = None
        best_z = -math.inf
        for xc, yc in candidates:
            if OpenCVBackend._peak_on_response_boundary(
                res, (xc, yc),
                image_clipped_left=clipped[0],
                image_clipped_right=clipped[1],
                image_clipped_top=clipped[2],
                image_clipped_bottom=clipped[3],
            ):
                continue
            x0c = sx0 + xc + half
            y0c = sy0 + yc + half
            quad = [] if _precomp_is_quadratic(precomp) else None
            u, v, ux, uy, vx, vy, z, conv = OpenCVBackend._icgn_refine(
                precomp, curr_f32, float(x0c), float(y0c),
                p_init,
                icgn[0], icgn[1], icgn[3], **_quad_kw(quad),
            )
            z = float(z)
            # Each competing peak is a start matched in this image.
            conv = conv and not _icgn_moved_from_start(u, v, p_init)
            if conv and math.isfinite(z) and z >= icgn[2] and z > best_z:
                best_z = z
                best = (x0c, y0c, u, v, ux, uy, vx, vy, z) + tuple(quad or ())
        if best is None:
            return 1, None
        if (best_z >= ICGN_CANDIDATE_MIN_ZNCC
                and best_z >= float(first_zncc) + ICGN_CANDIDATE_MIN_GAIN):
            return 2, best
        return 1, None

    @staticmethod
    def _tplmatch_one_icgn_detail(
        i: int,
        tpx: float, tpy: float,
        ref: np.ndarray, curr: np.ndarray,
        half: int, ss: int, sr: int,
        H: int, W: int,
        curr_f32: np.ndarray,
        icgn: Tuple[Any, ...],
        icgn_precomp=None,
        candidate_state: Optional[np.ndarray] = None,
        search_centre: Optional[Tuple[float, float]] = None,
        gradient_init: Optional[Tuple[float, float, float, float]] = None,
    ):
        """A version of the fixed-reference IC-GN first pass that also records the gradient terms (affine components).

        ``search_centre`` (current-image coordinates) moves only the integer
        search window, and ``gradient_init`` (du/dx, du/dy, dv/dx, dv/dy)
        starts every refinement from those gradients. Both are used by the
        carry-over path; omitted, the search is centred on the template and
        refinement starts without deformation, exactly as before.

        Rank 1 refinement is numerically identical to ``_tplmatch_one``'s
        IC-GN branch. With bspline5, an accepted rank 1 and a second integer
        peak within ICGN_CANDIDATE_TRIGGER_DELTA also refine ranks 2 and 3.
        A candidate is returned only when _icgn_candidate_switch's conditions
        hold; otherwise the rank 1 return values are unchanged. Also returns
        the four gradients and the acceptance flag (see Returns) without discarding
        it, since the downstream seed-retry pass (which uses a neighbor's
        affine warp as its initial guess) needs it. The template is cut at
        the integer grid point ``poi0`` (tpx/tpy); without ``search_centre`` the
        search is centred there too.

        Returns
        -------
        detail : tuple or None
            ``(i, ok, retryable, cx_f, cy_f, ux, uy, vx, vy, zncc)`` -- ``ok`` indicates
            "whether the first pass's acceptance condition was met (usable
            AND isfinite(zncc) AND zncc>=reject)". ``cx_f, cy_f =
            x0+u_refine, y0+v_refine`` is the match center in current-frame
            coordinates (same definition as ``_tplmatch_one``). The caller
            builds a bit-identical displacement from this, matching
            ``_tplmatch_one``. Rejected points have ``ok=False``. Returns
            ``None`` when the template cannot be cut out due to being out of
            bounds. With the quadratic shape function (``icgn[5]``) the tuple
            ends with the six second derivatives of the warp, and
            ``gradient_init`` may add the six starting ones.
        """
        if candidate_state is not None:
            candidate_state[i] = 0
        quadratic = icgn_shape_is_quadratic(icgn_settings_shape(icgn))
        tx, ty = int(round(tpx)), int(round(tpy))
        tmpl = ref[ty - half: ty + half + 1, tx - half: tx + half + 1]
        if tmpl.shape != (ss, ss):
            return None
        if search_centre is None:
            cx_s, cy_s = tx, ty
        else:
            cx_s = int(round(float(search_centre[0])))
            cy_s = int(round(float(search_centre[1])))
        sy0 = max(0, cy_s - half - sr)
        sy1 = min(H, cy_s + half + sr + 1)
        sx0 = max(0, cx_s - half - sr)
        sx1 = min(W, cx_s + half + sr + 1)
        patch = curr[sy0:sy1, sx0:sx1]
        if patch.shape[0] < tmpl.shape[0] or patch.shape[1] < tmpl.shape[1]:
            return None
        res = cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)
        _, _max_val, _, max_loc = cv2.minMaxLoc(res)
        clipped = (cx_s - half - sr < 0, cx_s + half + sr + 1 > W,
                   cy_s - half - sr < 0, cy_s + half + sr + 1 > H)
        if OpenCVBackend._peak_on_response_boundary(
            res,
            max_loc,
            image_clipped_left=clipped[0],
            image_clipped_right=clipped[1],
            image_clipped_top=clipped[2],
            image_clipped_bottom=clipped[3],
        ):
            return (i, False, False, float("nan"), float("nan"),
                    float("nan"), float("nan"), float("nan"),
                    float("nan"), float("nan")) + ((float("nan"),) * 6 if quadratic else ())
        precomp = (icgn_precomp if icgn_precomp is not None
                   else OpenCVBackend._icgn_precompute_at(
                       ref, tx, ty, ss, *_shape_args(icgn_settings_shape(icgn))))
        x0 = sx0 + max_loc[0] + half
        y0 = sy0 + max_loc[1] + half
        if gradient_init is None:
            p_init = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        else:
            gx_u, gy_u, gx_v, gy_v = (float(value) for value in tuple(gradient_init)[:4])
            p_init = (0.0, gx_u, gy_u, 0.0, gx_v, gy_v)
            if quadratic:
                p_init += tuple(float(value) for value in tuple(gradient_init)[4:10])
        quad = [] if quadratic else None
        u, v, ux, uy, vx, vy, zncc_i, conv = OpenCVBackend._icgn_refine(
            precomp, curr_f32, float(x0), float(y0),
            p_init,
            icgn[0], icgn[1], icgn[3], **_quad_kw(quad),
        )
        # The refinement starts at the integer peak (with the carried
        # gradients on the carry-over path): leaving it is another match.
        conv = conv and not _icgn_moved_from_start(u, v, p_init)
        ok = bool(conv and math.isfinite(zncc_i) and zncc_i >= icgn[2])
        state = 0
        if ok and icgn[3] in ICGN_CANDIDATE_INTERPOLATIONS:
            state, switched = OpenCVBackend._icgn_candidate_switch(
                res, max_loc, _max_val, sx0, sy0, half, H, W,
                clipped,
                precomp, curr_f32, icgn, zncc_i,
                p_init=p_init,
            )
            if state == 2:
                x0, y0, u, v, ux, uy, vx, vy, zncc_i = switched[:9]
                if quadratic:
                    quad = list(switched[9:15])
        if candidate_state is not None:
            candidate_state[i] = state
        # cx_f/cy_f use the same definition as _tplmatch_one (x0 + u_refine).
        # Return them **as np.float64**: this matches the promotion to float64
        # that numpy applies in the downstream `cx - poi0(float32)` with
        # _tplmatch_one, keeping the displacement bit-identical. A python
        # float would, under numpy's weak-scalar rules, give float32
        # arithmetic and a 1-ULP discrepancy.
        cx_f = x0 + u
        cy_f = y0 + v
        return (i, ok, True, cx_f, cy_f, float(ux), float(uy),
                float(vx), float(vy), float(zncc_i)) + tuple(
                    float(q) for q in (quad or ()))

    @staticmethod
    def _icgn_seed_retry_one(
        i: int,
        tpx: float, tpy: float,
        seed_ref_x: float, seed_ref_y: float,
        seed: Tuple[float, float, float, float, float, float],
        curr_f32: np.ndarray,
        half: int, H: int, W: int,
        icgn: Tuple[Any, ...],
        icgn_precomp=None,
        max_dev: float = 2.0,
    ):
        """Retry a rejected point using an accepted neighbor's affine warp.

        Predict the initial displacement/gradient from the neighbor, then
        call _icgn_refine without an integer ZNCC search. Acceptance requires
        a usable final warp, finite ZNCC above the first-pass threshold, and
        displacement within max_dev pixels of the prediction. Repeated texture
        can yield high-scoring false matches; this gate limits disagreement
        with the seed but does not certify correctness. Strong field curvature
        or an incorrect neighbor can also cause a valid target to be rejected.

        Parameters
        ----------
        tpx, tpy : float
            The target point's reference center (the integer grid ``poi0[i]``, since this is fixed-reference only).
        seed_ref_x, seed_ref_y : float
            The neighboring point's reference center (``poi0[n]``).
        seed : 6-tuple or 12-tuple
            The neighboring point's accepted warp ``(u_n, v_n, du/dx_n, du/dy_n, dv/dx_n, dv/dy_n)``,
            followed for the quadratic shape function by its six second
            derivatives. A quadratic seed predicts the target through
            ``shift_quadratic_warp`` (displacement, gradients and second
            derivatives at the target), an affine one through its gradients.

        Returns
        -------
        (i, True, u, v, ux, uy, vx, vy, zncc) or None
            The flag is always True: a retry that fails the IC-GN gate or the prediction-distance gate returns ``None``.
            Returns ``None`` when precomputation is absent/singular or the
            predicted center cannot fit the subset inside the image. With a
            quadratic precomp the tuple ends with the six second derivatives.
        """
        precomp = icgn_precomp
        if precomp is None:
            return None
        # No point retrying if precomp is singular (low texture / flat)
        if precomp[-1] is True:
            return None
        quadratic = _precomp_is_quadratic(precomp)
        # Target point's reference center minus the neighbor's reference center (px)
        dx = float(tpx) - float(seed_ref_x)
        dy = float(tpy) - float(seed_ref_y)
        second = ()
        if len(seed) == ICGN_QUADRATIC_WARP_WIDTH:
            # Predict the target through the neighbour's quadratic warp.
            (u_pred, v_pred, ux_n, uy_n, vx_n, vy_n,
             *second) = shift_quadratic_warp(seed, dx, dy)
            second = tuple(second) if quadratic else ()
        else:
            u_n, v_n, ux_n, uy_n, vx_n, vy_n = seed
            # Predict the target point's center displacement via the neighbor's affine warp
            u_pred = u_n + ux_n * dx + uy_n * dy
            v_pred = v_n + vx_n * dx + vy_n * dy
        ru = float(round(u_pred))
        rv = float(round(v_pred))
        tx = int(round(tpx))
        ty = int(round(tpy))
        x0 = tx + int(ru)
        y0 = ty + int(rv)
        # Skip if the integer initial center (x0,y0) does not fit inside the image with the whole subset
        if (x0 - half < 0 or x0 + half >= W or y0 - half < 0 or y0 + half >= H):
            return None
        p_init = (u_pred - ru, ux_n, uy_n, v_pred - rv, vx_n, vy_n) + second
        quad = [] if quadratic else None
        u, v, ux, uy, vx, vy, zncc_i, conv = OpenCVBackend._icgn_refine(
            precomp, curr_f32, float(x0), float(y0), p_init,
            icgn[0], icgn[1], icgn[3], **_quad_kw(quad),
        )
        ok = bool(conv and math.isfinite(zncc_i) and zncc_i >= icgn[2]
                  and all(math.isfinite(q) for q in (quad or ())))
        if not ok:
            return None
        # The retry's displacement is "integer initial center + subpixel u/v
        # - reference center (=tpx,tpy)" = accumulated displacement. With a
        # fixed reference, tpx=poi0 is an integer and the template is also
        # cut out from an integer position, so cx_f = x0 + u (the same form
        # as the first pass's x0+u). Hence u_total = (x0 + u) - tpx.
        u_total = (x0 + u) - float(tpx)
        v_total = (y0 + v) - float(tpy)
        # Limit deviation from the neighboring affine prediction. This product
        # guard can reject genuine high-curvature deformation as well as false
        # matches; it is not a universal displacement-error tolerance.
        if math.hypot(u_total - u_pred, v_total - v_pred) > max_dev:
            return None
        return (i, True, float(u_total), float(v_total),
                float(ux), float(uy), float(vx), float(vy), float(zncc_i)) + tuple(
                    float(q) for q in (quad or ()))

    def _icgn_seed_retry_pass(
        self,
        curr: np.ndarray,
        curr_f32: np.ndarray,
        ref_arr: np.ndarray,
        poi0: np.ndarray,
        icgn_pre,
        half: int, ss: int, sr: int,
        H: int, W: int,
        icgn: Tuple[Any, ...],
        displacements: np.ndarray,
        new_poi: np.ndarray,
        scores: np.ndarray,
        pool,
        n: int,
        affine_grads: Optional[np.ndarray] = None,
        second_out: Optional[np.ndarray] = None,
    ) -> None:
        """The fixed-reference IC-GN first pass + the neighbor-seeded retry pass.

        The retry pass borrows the idea of reliability-guided DIC, in which an
        accepted neighbor supplies the starting point of the next point: Pan (2009),
        https://doi.org/10.1364/AO.48.001535. It is an independent variant, not a
        re-implementation of that method. It retries only points rejected by the
        first pass, in at most 8 wavefront rounds, seeds each point from its
        highest-ZNCC accepted neighbor among 8, and uses no priority queue.

        1) First pass: runs IC-GN (including the gradient terms) at every
           grid point and writes successful points into
           displacements/new_poi/scores. **The write formula is bit-identical
           to the normal path** (since this is fixed-reference, cx_f=x0+u,
           displacement=(cx_f-poi0)). Rejected points are NaN.
        2) Retry: for each rejected point, selects the highest-zncc
           successful point among its 8 neighbors and calls _icgn_refine
           directly with that neighbor's affine warp as the initial guess
           (skipping the integer ZNCC search). The acceptance condition is
           the first-pass gate plus the prediction-distance gate. Since
           newly successful points can become seeds for the next round, this
           iterates wavefront-style "as long as progress is made" (capped at
           8 rounds). Parallelism via the existing pool is fine within each
           round (only a snapshot from before this round is read -- no
           contention).

        This path requires fixed reference, IC-GN, fallback="nan", and no
        progressive subset reduction. It does not retry configured search-
        boundary failures. Without a retained cache, reference invariants are
        recomputed only for points attempted in the current round.

        Passing ``affine_grads`` (n,4) collects each point's four affine
        displacement gradients (du/dx, du/dy, dv/dx, dv/dy) for IC-GN
        affine-gradient strain
        (strain_source="icgn_affine"). Writes the gradient (warp[:, 2:6]) for
        points that succeeded on the first pass as well as points rescued by
        the retry; points rejected by both are left as NaN (the caller must
        initialize them to NaN beforehand). This collection only happens when
        seed_retry_active (by design, limited to the fixed-reference IC-GN +
        fallback="nan" path). ``second_out`` (n,6), with the quadratic shape
        function, likewise receives the accepted points' second derivatives
        (the image re-match scores those original warps with them).
        """
        rows, cols = self._grid_shape
        icgn_reject = float(icgn[2])

        # --- Frame-local state recording each point's first-pass result (including the gradient terms) and its accept/reject status ---
        # ok[i]: True=succeeded (can become a seed), False=rejected (a retry candidate)
        ok = np.zeros(n, dtype=bool)
        # An integer peak on the search boundary is not an ordinary IC-GN
        # convergence failure. A neighbour-seeded retry bypasses that bounded
        # search, so boundary failures must never enter the retry wavefront.
        retryable = np.ones(n, dtype=bool)
        # Accepted warp (u, v, ux, uy, vx, vy; the quadratic shape adds the six
        # second derivatives); not a strict convergence flag.
        warp = np.full((n, icgn_warp_width(icgn_settings_shape(icgn))), np.nan,
                       dtype=np.float64)
        # Each point's ZNCC (priority used when selecting a seed among neighbors).
        znc = np.zeros(n, dtype=np.float64)
        candidate_state = np.zeros(n, dtype=np.int8)

        # The first pass's integer ZNCC search runs on curr (the raw
        # uint8/float frame), while IC-GN refinement runs on curr_f32
        # (float64 B-spline coefficients)
        # -- identical to _tplmatch_one.
        def _detail_job(i: int):
            return self._tplmatch_one_icgn_detail(
                i, float(poi0[i, 0]), float(poi0[i, 1]),
                ref_arr, curr, half, ss, sr, H, W, curr_f32, icgn,
                icgn_pre[i] if icgn_pre is not None else None,
                candidate_state,
            )

        def _write_first_pass(det):
            if det is None:
                return
            (idx, is_ok, may_retry, cx_f, cy_f,
             ux, uy, vx, vy, zncc_i) = det[:10]
            retryable[idx] = bool(may_retry)
            if is_ok:
                # Write bit-identically to _tplmatch_one: new_cx = tpx + (cx_f - tx).
                # Since this is fixed-reference, tpx = poi0 (float32->float), tx = round(tpx).
                tpx = float(poi0[idx, 0]); tpy = float(poi0[idx, 1])
                tx = int(round(tpx)); ty = int(round(tpy))
                cx = tpx + (cx_f - tx)
                cy = tpy + (cy_f - ty)
                displacements[idx] = [cx - poi0[idx, 0], cy - poi0[idx, 1]]
                new_poi[idx] = [cx, cy]
                scores[idx] = float(zncc_i)
                ok[idx] = True
                # For use as a seed: the total displacement from the reference center (= cx - poi0) and the affine gradient (the gradient is invariant under origin shift).
                # A quadratic warp also keeps its second derivatives (det[10:16]).
                warp[idx] = [cx - tpx, cy - tpy, ux, uy, vx, vy, *det[10:16]]
                znc[idx] = float(zncc_i)
                # NOTE: Collects the affine gradients (du/dx, du/dy, dv/dx, dv/dy) for IC-GN affine-gradient strain.
                if affine_grads is not None:
                    affine_grads[idx] = [ux, uy, vx, vy]
            else:
                displacements[idx] = [np.nan, np.nan]
                scores[idx] = 0.0
                # new_poi is left unmodified (keeps the poi0-derived previous value -- does not contaminate tracking)

        # First pass (serial / parallel)
        if pool is None or n < 32:
            for i in range(n):
                _write_first_pass(_detail_job(i))
        else:
            n_chunks = min(n, max(1, self._n_workers * 4))
            bounds = np.linspace(0, n, n_chunks + 1).astype(int)
            ranges = [(int(bounds[c]), int(bounds[c + 1]))
                      for c in range(n_chunks) if bounds[c + 1] > bounds[c]]

            def _detail_chunk(rng):
                lo, hi = rng
                return [d for d in (_detail_job(i) for i in range(lo, hi))
                        if d is not None]

            for chunk in pool.map(_detail_chunk, ranges):
                for det in chunk:
                    _write_first_pass(det)

        first_pass_ok = ok.copy()

        total_recovered = self._icgn_neighbour_retry_rounds(
            curr_f32=curr_f32, ref_arr=ref_arr, poi0=poi0, icgn_pre=icgn_pre,
            half=half, ss=ss, H=H, W=W, icgn=icgn, ok=ok, retryable=retryable,
            warp=warp, znc=znc, displacements=displacements, new_poi=new_poi,
            scores=scores, pool=pool, affine_grads=affine_grads,
        )

        if second_out is not None and warp.shape[1] == ICGN_QUADRATIC_WARP_WIDTH:
            second_out[ok] = warp[ok, 6:12]
        if total_recovered:
            logger.debug("IC-GN seed retry: %d 点を近傍ワープで救済（reject_zncc=%.3f）",
                         total_recovered, icgn_reject)
        self.last_icgn_candidate_diagnostics = {
            "triggered": int(np.count_nonzero(candidate_state >= 1)),
            "switched": int(np.count_nonzero(candidate_state == 2)),
            "state": candidate_state.reshape(rows, cols),
            "first_pass_ok": first_pass_ok.reshape(rows, cols),
        }

    def _carryover_trust_review(self, *, init, source, ok, warp, znc, kind,
                                displacements, new_poi, scores) -> int:
        """Withdraw solutions that neither continue nor are confirmed by anchored neighbours.

        ``init`` and ``source`` are this image's starts and start kinds
        (_carryover_initial_guesses); the other arrays are the reviewed
        solutions, and the withdrawn points are cleared in them in place.

        - Trusted: ZNCC at least the image's median ZNCC of accepted solutions
          minus CARRY_TRUST_MARGIN.
        - Anchored (self._carry_anchor, carried from image to image): confirmed
          when it entered, and continuous since. An anchored point for which at
          least _MIN_TRACKING_NEIGHBOURS confirmers predict a median position
          farther than CARRY_TRUST_CONFIRM (either axis) loses its anchor but
          keeps its value.
        - Continuous: a fresh start (the point's own previous solution) and a
          step from it within CARRY_TRUST_HOP px (either axis) of the reference
          step: the median step of the 8-neighbours that were anchored, are
          trusted and have a fresh start (with fewer than
          _MIN_TRACKING_NEIGHBOURS of them, the median of all such points).
          Because the reference comes from anchored, trusted points, a few
          neighbours that shift by one texture period together next to anchored
          points that do not shift are not continuous either; a trusted group
          that makes up most of each member's anchored neighbours is.
        - Confirmed: at least _MIN_TRACKING_NEIGHBOURS 8-neighbours that were
          anchored, are trusted and are continuous predict the point from their
          displacement and displacement gradients, and the median of these
          predictions lies within CARRY_TRUST_CONFIRM px of it on both axes.
        A solution that is not continuous and not confirmed is withdrawn; a
        continuous solution is never withdrawn here. When no accepted point is
        anchored (the first analysed image, or after every anchor was lost),
        trusted points take the anchors' place for that image, and a solution
        is withdrawn only when at least _MIN_TRACKING_NEIGHBOURS of them predict
        it and the median of their predictions lies farther than
        CARRY_TRUST_CONFIRM (either axis); the others keep their values, and
        only the confirmed ones become anchors.
        Returns the number of withdrawn points.
        """
        rows, cols = self._grid_shape
        n = len(ok)
        anchor_prev = self._carry_anchor
        if anchor_prev is None or len(anchor_prev) != n:
            anchor_prev = np.zeros(n, dtype=bool)
        if rows * cols != n or not np.any(ok):
            self._carry_anchor = np.zeros(n, dtype=bool)
            return 0
        median_score = float(np.median(znc[ok]))
        trust = ok & (znc >= median_score - CARRY_TRUST_MARGIN)
        bootstrap = not np.any(anchor_prev & ok)

        def around(field):
            """(8, n, k) values of the 8-neighbours of each grid point (NaN outside)."""
            grid = field.reshape(rows, cols, -1)
            padded = np.pad(grid, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
            return np.stack([padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
                             for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                             if dr or dc]).reshape(8, n, -1)

        fresh = np.asarray(source) == 1
        step = np.where((ok & fresh)[:, None], warp[:, :2] - init[:, :2], np.nan)
        pool = trust & fresh & (True if bootstrap else anchor_prev)
        ref_step = np.where(pool[:, None], step, np.nan)
        stack = around(ref_step)
        support = np.isfinite(stack).all(axis=-1).sum(axis=0)
        local = _nanmedian_axis0(stack)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            common = np.nanmedian(ref_step, axis=0)
        reference = np.where((support >= _MIN_TRACKING_NEIGHBOURS)[:, None], local,
                             common[None, :])
        with np.errstate(invalid="ignore"):
            continuous = fresh & (np.abs(step - reference).max(axis=1) <= CARRY_TRUST_HOP)
        candidates = ok & ~continuous

        confirmers = trust & (True if bootstrap else (anchor_prev & continuous))
        width = warp.shape[1]
        quadratic = width == ICGN_QUADRATIC_WARP_WIDTH
        p0 = np.asarray(self._poi0, dtype=np.float64)
        w = around(np.where(confirmers[:, None], warp, np.nan))
        q = around(p0)
        dx = p0[None, :, 0] - q[..., 0]
        dy = p0[None, :, 1] - q[..., 1]
        pu = w[..., 0] + w[..., 2] * dx + w[..., 3] * dy
        pv = w[..., 1] + w[..., 4] * dx + w[..., 5] * dy
        if quadratic:
            pu = pu + 0.5 * w[..., 6] * dx * dx + w[..., 7] * dx * dy + 0.5 * w[..., 8] * dy * dy
            pv = pv + 0.5 * w[..., 9] * dx * dx + w[..., 10] * dx * dy + 0.5 * w[..., 11] * dy * dy
        predictions = np.stack((pu, pv), axis=-1)
        count = np.isfinite(predictions).all(axis=-1).sum(axis=0)
        median = _nanmedian_axis0(predictions)
        with np.errstate(invalid="ignore"):
            agree = np.abs(warp[:, :2] - median).max(axis=1) <= CARRY_TRUST_CONFIRM
        supported = count >= _MIN_TRACKING_NEIGHBOURS
        confirmed = supported & agree
        if bootstrap:
            # Without anchors no solution has a record to break, so only what at
            # least _MIN_TRACKING_NEIGHBOURS trusted neighbours contradict is
            # withdrawn. A point that too few trusted neighbours can judge (a
            # corner next to a failed point, say) keeps its value without an
            # anchor; if it hops later, the usual confirmation applies.
            withdraw = candidates & supported & ~agree
        else:
            withdraw = candidates & ~confirmed
        # An anchored point that continues keeps its anchor unless three or more
        # confirmers place it farther than CARRY_TRUST_CONFIRM; a confirmed point
        # becomes anchored. A withdrawn or missing point has no anchor.
        far = supported & ~agree
        self._carry_anchor = ok & ~withdraw & ((anchor_prev & continuous & ~far) | confirmed)
        if not np.any(withdraw):
            return 0
        ok[withdraw] = False
        warp[withdraw] = np.nan
        znc[withdraw] = 0.0
        kind[withdraw] = CARRY_FAILED
        displacements[withdraw] = [np.nan, np.nan]
        scores[withdraw] = 0.0
        new_poi[withdraw] = self._poi[withdraw]
        return int(np.count_nonzero(withdraw))

    def _carryover_neighbour_check(
        self, *, curr_f32, poi0, icgn_pre, half, ss, H, W, icgn, ok, warp, znc,
        kind, displacements, new_poi, scores, pool, resolver=None,
    ) -> int:
        """Re-solve accepted points that disagree with their neighbours.

        Each accepted 8-neighbour predicts the point through its warp
        (u + du/dx dx + du/dy dy, and likewise v). Where at least
        _MIN_TRACKING_NEIGHBOURS predictions exist and the point is farther
        than CARRY_NEIGHBOUR_DEV from their median on either axis, IC-GN starts
        again from that median with the neighbours' median gradients (the
        neighbour-seeded retry and its prediction gate). The new solution
        replaces the old one only with a higher ZNCC, so a real discontinuity
        that correlates better stays. ``warp``, ``znc``, ``kind`` and
        the output arrays are updated in place (``ok`` is only read); returns the replaced count.
        ``resolver(jobs, coefficients)`` (the GPU route's
        _carry_review_resolver) solves the jobs instead of ``pool``.
        """
        rows, cols = self._grid_shape
        n = len(poi0)
        if rows * cols != n or not np.any(ok):
            return 0
        width = warp.shape[1]
        quadratic = width == ICGN_QUADRATIC_WARP_WIDTH
        p0 = np.asarray(poi0, dtype=np.float64).reshape(rows, cols, 2)
        grid = np.where(ok[:, None], warp, np.nan).reshape(rows, cols, width)
        padded_w = np.pad(grid, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
        padded_p = np.pad(p0, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
        predictions, gradients, seconds = [], [], []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if not (dr or dc):
                    continue
                w = padded_w[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
                q = padded_p[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
                dx, dy = p0[..., 0] - q[..., 0], p0[..., 1] - q[..., 1]
                if quadratic:
                    # The neighbour's quadratic warp re-expanded at the point
                    # (shift_quadratic_warp): displacement and gradients there.
                    predictions.append(np.stack(
                        (w[..., 0] + w[..., 2] * dx + w[..., 3] * dy
                         + 0.5 * w[..., 6] * dx * dx + w[..., 7] * dx * dy
                         + 0.5 * w[..., 8] * dy * dy,
                         w[..., 1] + w[..., 4] * dx + w[..., 5] * dy
                         + 0.5 * w[..., 9] * dx * dx + w[..., 10] * dx * dy
                         + 0.5 * w[..., 11] * dy * dy), axis=-1))
                    gradients.append(np.stack(
                        (w[..., 2] + w[..., 6] * dx + w[..., 7] * dy,
                         w[..., 3] + w[..., 7] * dx + w[..., 8] * dy,
                         w[..., 4] + w[..., 9] * dx + w[..., 10] * dy,
                         w[..., 5] + w[..., 10] * dx + w[..., 11] * dy), axis=-1))
                    seconds.append(w[..., 6:12])
                    continue
                predictions.append(np.stack(
                    (w[..., 0] + w[..., 2] * dx + w[..., 3] * dy,
                     w[..., 1] + w[..., 4] * dx + w[..., 5] * dy), axis=-1))
                gradients.append(w[..., 2:6])
        predictions = np.stack(predictions)
        support = np.isfinite(predictions).all(axis=-1).sum(axis=0).reshape(-1)
        median = _nanmedian_axis0(predictions).reshape(-1, 2)
        median_grad = _nanmedian_axis0(np.stack(gradients)).reshape(-1, 4)
        if quadratic:
            # The seed's six second derivatives: the neighbours' median.
            median_grad = np.concatenate(
                (median_grad, _nanmedian_axis0(np.stack(seconds)).reshape(-1, 6)), axis=1)
        with np.errstate(invalid="ignore"):
            far = np.abs(warp[:, :2] - median).max(axis=1) > CARRY_NEIGHBOUR_DEV
        suspects = np.flatnonzero(ok & (support >= _MIN_TRACKING_NEIGHBOURS) & far)
        if suspects.size == 0:
            return 0
        if callable(curr_f32):
            # The GPU path prepares the current image only when needed.
            curr_f32 = curr_f32()
        max_dev = float(getattr(self.params, "icgn_seed_retry_max_dev", 2.0))

        def _job(i):
            precomp = icgn_pre[i] if icgn_pre is not None else None
            if precomp is None:
                tx = int(round(float(poi0[i, 0])))
                ty = int(round(float(poi0[i, 1])))
                precomp = self._icgn_precompute_at(
                    self._ref, tx, ty, ss, *_shape_args(icgn_settings_shape(icgn)))
                if precomp is None:
                    return None
            seed = (float(median[i, 0]), float(median[i, 1]),
                    *(float(g) for g in median_grad[i]))
            # The seed is placed at the point itself, so the prediction is
            # the neighbours' median and the gate measures from it.
            return self._icgn_seed_retry_one(
                int(i), float(poi0[i, 0]), float(poi0[i, 1]),
                float(poi0[i, 0]), float(poi0[i, 1]), seed, curr_f32,
                half, H, W, icgn, precomp, max_dev=max_dev)

        if resolver is not None:
            results = resolver([
                (int(i), float(poi0[i, 0]), float(poi0[i, 1]),
                 float(poi0[i, 0]), float(poi0[i, 1]),
                 (float(median[i, 0]), float(median[i, 1]),
                  *(float(g) for g in median_grad[i])))
                for i in suspects], curr_f32)
        elif pool is None or suspects.size < 32:
            results = [_job(i) for i in suspects]
        else:
            results = list(pool.map(_job, suspects))
        replaced = 0
        for res in results:
            if res is None:
                continue
            (i, is_ok, u_total, v_total, ux, uy, vx, vy, zncc_i) = res[:9]
            if not is_ok or not zncc_i > znc[i]:
                continue
            cx = np.float64(poi0[i, 0]) + u_total
            cy = np.float64(poi0[i, 1]) + v_total
            displacements[i] = [cx - poi0[i, 0], cy - poi0[i, 1]]
            new_poi[i] = [cx, cy]
            scores[i] = float(zncc_i)
            warp[i] = [u_total, v_total, ux, uy, vx, vy, *res[9:15]]
            znc[i] = float(zncc_i)
            kind[i] = CARRY_FAILED
            replaced += 1
        return replaced

    def _icgn_neighbour_retry_rounds(
        self, *, curr_f32, ref_arr, poi0, icgn_pre, half, ss, H, W, icgn,
        ok, retryable, warp, znc, displacements, new_poi, scores, pool,
        affine_grads=None, resolver=None,
    ) -> int:
        """Run the neighbour-seeded retry wavefront and return the rescued count.

        ``ok``, ``warp`` and ``znc`` are updated in place for rescued points,
        together with the output arrays. Each round reads only the state left
        by the preceding round (see _icgn_seed_retry_pass).
        ``resolver(jobs, coefficients)`` (the GPU carry-over route's
        _carry_review_resolver) solves each round's jobs instead of ``pool``.
        """
        rows, cols = self._grid_shape
        # --- Retry (wavefront) ---
        # 8-neighbor offsets (grid coordinates).
        NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        MAX_ROUNDS = 8
        total_recovered = 0
        for _round in range(MAX_ROUNDS):
            # Rejected points to retry this round (reads the snapshot ok from before this round).
            pending = np.flatnonzero((~ok) & retryable)
            if pending.size == 0:
                break

            # For each rejected point, select the highest-zncc among its 8
            # successful neighbors to build a seed candidate. Only the
            # snapshot (ok, warp, znc) is read -- no contention even under
            # parallelism within a round.
            jobs = []  # (i, seed_ref_x, seed_ref_y, seed_tuple)
            for i in pending:
                r = i // cols
                c = i % cols
                best_n = -1
                best_z = -np.inf
                for (dr, dc) in NB:
                    rr = r + dr
                    cc = c + dc
                    if 0 <= rr < rows and 0 <= cc < cols:
                        j = rr * cols + cc
                        if ok[j] and znc[j] > best_z:
                            best_z = znc[j]
                            best_n = j
                if best_n < 0:
                    continue
                jobs.append((
                    int(i),
                    float(poi0[best_n, 0]), float(poi0[best_n, 1]),
                    tuple(float(x) for x in warp[best_n]),
                ))

            if not jobs:
                break
            if callable(curr_f32):
                # The GPU carry-over path prepares the current image only
                # when a point is retried.
                curr_f32 = curr_f32()

            def _retry_job(job):
                (i, srx, sry, seed) = job
                precomp = icgn_pre[i] if icgn_pre is not None else None
                if precomp is None:
                    # A memory-budget decision must not disable numerical
                    # retries. Build only this point's temporary invariants.
                    tx = int(round(float(poi0[i, 0])))
                    ty = int(round(float(poi0[i, 1])))
                    precomp = self._icgn_precompute_at(
                        ref_arr, tx, ty, ss, *_shape_args(icgn_settings_shape(icgn)))
                    if precomp is None:
                        return None
                return self._icgn_seed_retry_one(
                    i, float(poi0[i, 0]), float(poi0[i, 1]),
                    srx, sry, seed, curr_f32, half, H, W, icgn,
                    precomp,
                    max_dev=float(getattr(self.params, "icgn_seed_retry_max_dev", 2.0)),
                )

            if resolver is not None:
                results = resolver([(i, float(poi0[i, 0]), float(poi0[i, 1]), srx, sry, seed)
                                    for (i, srx, sry, seed) in jobs], curr_f32)
            elif pool is None or len(jobs) < 32:
                results = [_retry_job(j) for j in jobs]
            else:
                results = list(pool.map(_retry_job, jobs))

            # Accepted: writes the points rescued this round (they can become seeds for the next round).
            round_recovered = 0
            for res in results:
                if res is None:
                    continue
                (idx, is_ok, u_total, v_total, ux, uy, vx, vy, zncc_i) = res[:9]
                if not is_ok:
                    continue
                # NumPy float64 centres, as in the first pass: the stored
                # float32 displacement is then the rounded float64 difference
                # (a Python float here would make NumPy 2 subtract in float32
                # and lose up to one float32 ulp of the absolute coordinate).
                cx = np.float64(poi0[idx, 0]) + u_total
                cy = np.float64(poi0[idx, 1]) + v_total
                displacements[idx] = [cx - poi0[idx, 0], cy - poi0[idx, 1]]
                new_poi[idx] = [cx, cy]
                scores[idx] = float(zncc_i)
                ok[idx] = True
                warp[idx] = [u_total, v_total, ux, uy, vx, vy, *res[9:15]]
                znc[idx] = float(zncc_i)
                # NOTE: Also includes the rescued point's affine gradients in the IC-GN affine-gradient strain (warp is already updated).
                if affine_grads is not None:
                    affine_grads[idx] = [ux, uy, vx, vy]
                round_recovered += 1

            total_recovered += round_recovered
            if round_recovered == 0:
                break
        return total_recovered

    def prepare_matching_frame(self, image: np.ndarray) -> np.ndarray:
        """Return the current frame as the array that is matched against ``self._ref``."""
        if self._ref is None:
            raise RuntimeError(tr("set_reference() を先に呼び出してください。"))
        norm = self._intensity_norm
        if norm is not None and norm.stage == INTENSITY_STAGE_BEFORE_PREPROCESS:
            region = self._intensity_region
            native = (to_native_float32(np.asarray(image)) if region is None
                      else to_native_float32(np.asarray(image), region=region))
            curr = self._to_gray(native)
            curr = (apply_intensity_normalization(curr, norm) if region is None
                    else apply_intensity_normalization(curr, norm, region=region))
            return preprocess_for_dic(curr, self.params)
        curr = self._to_gray(image)
        if self._match_input_dtype != curr.dtype:
            if self._match_input_dtype == np.uint8:
                raise ValueError(
                    tr("参照画像は 8bit ですが、解析画像の画素の型は {dtype} です。同じ型の画像を渡してください。").format(
                        dtype=curr.dtype
                    )
                )
            curr = curr.astype(self._match_input_dtype, copy=False)
        curr = preprocess_for_dic(curr, self.params)
        if norm is not None:
            curr = apply_intensity_normalization(to_native_float32(curr), norm)
        return curr

    def process_frame(
        self, image: np.ndarray, *, global_motion_transform: Optional[np.ndarray | GlobalMotionEstimate] = None,
    ) -> DICResult:
        if self._cpu_point_reset_required:
            raise RuntimeError(tr("参照画像を設定し直してから再解析してください。"))
        try:
            self._prepare_cpu_point_execution()
            self._check_cpu_point_cancellation()
            return self._process_frame_impl(
                image, global_motion_transform=global_motion_transform)
        except BaseException:
            if (self._cpu_execution_plan is not None
                    and self._cpu_execution_plan.mode == "processes"):
                # GMC may already have prepared this image. A stopped/failed
                # frame is discarded by its sequence owner; continuing this
                # engine requires a fresh reference, not a second GMC update.
                self._close_cpu_point_executor()
                self._cpu_point_reset_required = True
            raise

    def _process_frame_impl(
        self, image: np.ndarray, *, global_motion_transform: Optional[np.ndarray | GlobalMotionEstimate] = None,
    ) -> DICResult:
        validate_active_dic_method(self.params)
        self.last_icgn_candidate_diagnostics = None
        if self._ref is None or self._poi is None:
            raise RuntimeError(tr("set_reference() を先に呼び出してください。"))

        curr = self.prepare_matching_frame(image)
        n = len(self._poi)
        global_centres = None
        global_accepted = False
        updated_reference = self.params.update_reference or self.params.adaptive_reference
        self.last_search_centres = None
        if self.params.global_motion_comp:
            tracker = self._global_motion_tracker
            assert tracker is not None and self._poi0 is not None
            if global_motion_transform is None:
                if self._global_motion_external_anchor is not None:
                    anchor_image, anchor_matrix = self._global_motion_external_anchor
                    tracker.reanchor(anchor_image, anchor_matrix)
                    self._global_motion_external_anchor = None
                matrix = tracker.update(image)
                self.last_global_motion_diagnostics = dict(tracker.last_diagnostics)
                global_accepted = bool(tracker.last_diagnostics.get("accepted", False))
            else:
                prepared = global_motion_transform
                global_accepted = (
                    bool(prepared.accepted) if isinstance(prepared, GlobalMotionEstimate) else True)
                matrix = np.asarray(
                    prepared.transform if isinstance(prepared, GlobalMotionEstimate) else prepared,
                    dtype=np.float64)
                if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
                    raise ValueError("Global-motion transform must be a finite 2x3 matrix")
                # Prepass/parallel clients need no local feature calculation.
                # Remember the last image lazily in case a caller later returns
                # to the ordinary sequential process_frame(image) API.
                if global_accepted:
                    self._global_motion_external_anchor = (np.array(image, copy=True), matrix.copy())
                self.last_global_motion_diagnostics = {"source": "prepared_trajectory"}
                if isinstance(prepared, GlobalMotionEstimate):
                    self.last_global_motion_diagnostics["accepted"] = global_accepted
            if updated_reference:
                assert self._gm_material_coordinates is not None
                if global_accepted:
                    global_centres = self._gm_material_coordinates @ matrix[:, :2].T + matrix[:, 2]
                else:
                    # The held map does not describe the current image. Use
                    # the last measured positions without attaching new local
                    # matches to that stale map (important on later recovery).
                    positions = self._a_pos if self.params.adaptive_reference else self._poi
                    global_centres = positions.astype(np.float64).copy()
            else:
                global_centres = self._poi0.astype(np.float64) @ matrix[:, :2].T + matrix[:, 2]
            self.last_search_centres = global_centres.copy()
            self._gm_last_transform = matrix.copy()
            offset = np.median(global_centres - self._poi0, axis=0)
            self._gm_last_offset = (float(offset[0]), float(offset[1]))
        # Failed tracking is unknown displacement, not true zero motion.
        displacements = np.full((n, 2), np.nan, dtype=np.float32)
        # Invalid/unprocessed points have no measured quality.  NaN keeps
        # them distinct from a valid zero-correlation measurement.
        scores = np.full(n, np.nan, dtype=np.float32)
        new_poi = self._poi.copy()
        half = self.params.subset_size // 2
        ss = self.params.subset_size
        # NOTE: IC-GN affine gradients (for IC-GN affine-gradient strain). The (n,4) array
        # is filled by the carry-over path (IC-GN, icgn_fallback="nan"), the fixed-reference
        # IC-GN neighbor-seeded retry path, and a GPU IC-GN provider (icgn_seed_retry on). Otherwise it stays
        # None, and DICParameters has already normalized strain_source="icgn_affine"
        # to "grid" at construction; a None here with "icgn_affine" is an error (see below).
        affine_grads: Optional[np.ndarray] = None
        progressive_frame_diagnostics: Optional[Dict[str, Any]] = None
        progressive_subset_size: Optional[np.ndarray] = None
        rematch_context = None

        # An explicit provider owns the complete point batch, so creating a
        # subset CPU pool would waste resources and obscure execution records.
        pool = None if self._zncc_provider is not None else self._get_pool()

        stateful_updates = None
        # Fixed reference started from each point's previous solution; a GPU
        # provider matches the points and the review stays here.
        if self.params.fixed_reference_carryover and self._carry_age is not None:
            # With progressive reduction the points run the progressive chain
            # (on the CPU or the provider); its sizes and counts come back here.
            progressive_out = {} if self._progressive_config.enabled else None
            affine_grads = self._match_carryover(
                curr, displacements, scores, new_poi, half, ss,
                global_centres=global_centres, progressive_out=progressive_out)
            if progressive_out is not None:
                progressive_subset_size = progressive_out["subset_size"]
                progressive_frame_diagnostics = progressive_out["diagnostics"]
                self._progressive_last_diagnostics = progressive_frame_diagnostics
            if self._uses_stateful_provider():
                stateful_updates = np.zeros(len(self._poi0), dtype=np.uint8)
        elif self._uses_stateful_provider():
            stateful_updates = self._match_stateful_provider(
                curr, displacements, scores, new_poi, half, global_centres)
        # NOTE: Adaptive reference update mode (TplMatch only, per-subset template)
        elif self.params.adaptive_reference and self._a_tmpl is not None:
            if global_centres is None:
                self._match_adaptive(curr, displacements, scores, new_poi, half, ss)
            else:
                self._match_adaptive(curr, displacements, scores, new_poi, half, ss,
                                     search_centres=global_centres)
        else:  # TplMatch (ZNCC + subpixel)
            sr = self.params.search_range
            H, W = curr.shape

            ref_arr = self._ref
            poi = self._poi
            poi0 = self._poi0   # base for accumulated displacement (original grid, unchanged)

            spm = self.params.subpixel_method

            # Prepare a read-only current image or B-spline coefficient array
            # once per frame and share it between independent subset jobs.
            use_icgn = (spm == "icgn")
            # A provider that declares IC-GN support (validated at
            # construction) refines every point itself and returns 12-column
            # rows; the CPU frame preparation, reference precomputation and
            # neighbour-seeded retry pass below are then skipped instead of
            # being computed and overwritten.
            provider_icgn = bool(use_icgn and self._zncc_provider is not None)
            curr_f32 = (OpenCVBackend._icgn_prepare_frame(curr, str(self.params.icgn_interp))
                        if use_icgn and not provider_icgn else None)
            icgn = self._icgn_settings() if use_icgn else None

            # GMC predicts each current search centre using image tracking;
            # the template follows the selected reference policy, while final
            # displacement remains relative to the original material grid.
            gmc = bool(self.params.global_motion_comp)
            progressive_active = bool(self._progressive_config.enabled)
            progressive_records = [None] * n if progressive_active and self._zncc_provider is None else None
            progressive_icgn_attempted = (
                np.zeros(n, dtype=bool)
                if progressive_active and use_icgn
                else None
            )
            progressive_icgn_succeeded = (
                np.zeros(n, dtype=bool)
                if progressive_active and use_icgn
                else None
            )

            # NOTE: Cross-frame cache of the IC-GN reference precomputation
            # (see _fixed_reference_icgn_cache); fixed reference only.
            icgn_pre: Optional[List] = None
            if use_icgn and not provider_icgn and not self.params.update_reference:
                icgn_pre = self._fixed_reference_icgn_cache(ref_arr, poi0, half, ss)

            sequential_context = None
            if self.params.update_reference:
                sequential_context = {
                    "template_centres": poi,
                    "search_centres": global_centres if gmc else poi,
                    "ref_arr": ref_arr, "curr": curr, "half": half, "ss": ss,
                    "sr": sr, "H": H, "W": W, "spm": spm,
                    "curr_f32": curr_f32, "icgn": icgn,
                }

                def _tpl_job(i: int):
                    return _match_sequential_point(i, sequential_context)

            elif gmc:
                assert global_centres is not None
                template_centres = poi if self.params.update_reference else poi0

                def _tpl_job(i: int):
                    return self._tplmatch_one(
                        i,
                        float(template_centres[i, 0]), float(template_centres[i, 1]),
                        float(global_centres[i, 0]), float(global_centres[i, 1]),  # search centre (curr)
                        ref_arr, curr, half, ss, sr, H, W, spm, curr_f32, icgn,
                        icgn_pre[i] if icgn_pre is not None else None,
                        **({"correct_reference_bias": True} if self.params.update_reference else {}),
                    )
            elif progressive_active:
                subset_sequence = self._progressive_config.subset_sequence(ss)
                refine_radii = self._progressive_config.refine_search_radii
                # IC-GN is deliberately not run at every shrinking stage.
                # The existing parabolic peak fit supplies the next stage's
                # seed; only the last actually accepted subset is refined by
                # IC-GN below.
                progressive_tracking_subpixel = (
                    "parabola" if use_icgn else spm
                )

                def _tpl_job(i: int):
                    progressive = match_progressive_point(
                        ref_arr,
                        curr,
                        (float(poi0[i, 0]), float(poi0[i, 1])),
                        subset_sequence=subset_sequence,
                        capture_radius=sr,
                        refine_search_radii=refine_radii,
                        subpixel_method=progressive_tracking_subpixel,
                        subpixel_offset=OpenCVBackend._subpixel_offset,
                    )
                    assert progressive_records is not None
                    progressive_records[i] = progressive
                    if (
                        progressive.selected_subset_size is not None
                        and progressive.displacement_xy is not None
                    ):
                        du, dv = progressive.displacement_xy
                        correlation = float(progressive.correlation)
                        if use_icgn:
                            assert icgn is not None and curr_f32 is not None
                            assert progressive_icgn_attempted is not None
                            assert progressive_icgn_succeeded is not None
                            progressive_icgn_attempted[i] = True
                            selected_size = int(
                                progressive.selected_subset_size
                            )
                            # The ordinary IC-GN cache contains target-size
                            # templates.  Reuse it when the chain reached the
                            # target; retained larger sizes are precomputed on
                            # demand for this final refinement only.
                            selected_precomp = (
                                icgn_pre[i]
                                if (
                                    selected_size == ss
                                    and icgn_pre is not None
                                )
                                else None
                            )
                            refined = self._progressive_icgn_refine_one(
                                float(poi0[i, 0]),
                                float(poi0[i, 1]),
                                ref_arr,
                                curr_f32,
                                selected_size,
                                (float(du), float(dv)),
                                icgn,
                                selected_precomp,
                            )
                            if refined is not None:
                                du, dv, correlation = refined
                                progressive_icgn_succeeded[i] = True
                        cx = float(poi0[i, 0]) + float(du)
                        cy = float(poi0[i, 1]) + float(dv)
                        return (
                            i, float(du), float(dv), cx, cy,
                            correlation,
                        )
                    # If the chain accepted no subset (the first, largest one
                    # failed), run the ordinary target-subset match for this
                    # point, with the same helper and arguments as when the
                    # feature is OFF.
                    return self._tplmatch_one(
                        i,
                        float(poi[i, 0]), float(poi[i, 1]),
                        float(poi[i, 0]), float(poi[i, 1]),
                        ref_arr, curr, half, ss, sr, H, W, spm, curr_f32, icgn,
                        icgn_pre[i] if icgn_pre is not None else None,
                    )
            else:
                def _tpl_job(i: int):
                    return self._tplmatch_one(
                        i,
                        float(poi[i, 0]), float(poi[i, 1]),
                        float(poi[i, 0]), float(poi[i, 1]),
                        ref_arr, curr, half, ss, sr, H, W, spm, curr_f32, icgn,
                        icgn_pre[i] if icgn_pre is not None else None,
                        correct_reference_bias=self.params.update_reference,
                    )

            # NOTE: Neighbor-seeded retry pass. Only active
            # for fixed reference (update_reference/GMC/adaptive_reference
            # all disabled), progressive reduction disabled, AND IC-GN.
            # Records the first pass's details
            # (displacement + affine gradient + accept/reject), then rescues
            # rejected points by retrying with an accepted neighbor's warp.
            # This CPU pass runs only when no provider handles IC-GN
            # (provider_icgn above); a GPU IC-GN provider performs the same
            # retry in the worker and returns the result in its rows.
            # fallback="parabola" follows a different policy of filling
            # IC-GN-rejected points with a 3-point value (although search-
            # boundary or invalid-template failures can still be NaN), so
            # seed retry is only enabled when fallback="nan". This keeps the
            # first pass's success/reject writes bit-identical to
            # _tplmatch_one(fallback="nan"), guaranteeing unchanged behaviour
            # on any frame where every point succeeds.
            seed_retry_active = (
                use_icgn
                and not provider_icgn
                and bool(getattr(self.params, "icgn_seed_retry", False))
                # Progressive IC-GN has its own explicit final refinement.
                # Running the neighbour-seeded pass here would bypass the
                # complete large-to-small chain and replace its result.
                and not progressive_active
                and not gmc
                and not self.params.update_reference
                and not self.params.adaptive_reference
                and icgn is not None and curr_f32 is not None
                and str(self.params.icgn_fallback) == "nan"
            )
            handled = False
            if seed_retry_active:
                # NOTE: Collects (n,4) affine gradients for IC-GN affine-gradient strain
                # (rejected points are NaN). Only collected when
                # seed_retry_active (the carry-over and GPU IC-GN paths fill it elsewhere).
                affine_grads = np.full((n, 4), np.nan, dtype=np.float64)
                second = (np.full((n, 6), np.nan, dtype=np.float64)
                          if icgn_shape_is_quadratic(icgn_settings_shape(icgn)) else None)
                self._icgn_seed_retry_pass(
                    curr, curr_f32, ref_arr, poi0, icgn_pre,
                    half, ss, sr, H, W, icgn,
                    displacements, new_poi, scores, pool, n,
                    affine_grads=affine_grads, second_out=second,
                )
                if self._zncc_provider is None and icgn[3] in ("bspline3", "bspline5"):
                    # Retain only local references until the raw result is
                    # assembled. No image/coefficients enter DICResult.
                    rematch_context = (ref_arr, curr_f32, icgn_pre, poi0, sr, icgn, second)
                handled = True

            gpu_done = handled
            if self._zncc_provider is not None:
                # The provider handles the whole point batch or fails.  Do
                # not catch provider exceptions and do not fill omitted rows
                # on the CPU: the caller decides whether the *entire
                # sequence* is retried from frame zero.
                match_rows = getattr(self._zncc_provider, "match_rows", None)
                if match_rows is not None:
                    # Array hand-off: the complete (n, 6) matrix is checked
                    # and stored with NumPy instead of per-point Python work.
                    # The stored values are bit-identical to the tuple loop.
                    provider_matrix = match_rows(curr, subpixel_method=spm)
                    try:
                        provider_array = np.asarray(provider_matrix)
                    except (TypeError, ValueError) as exc:
                        # Rows of unequal length cannot form a table.
                        if use_icgn:
                            raise RuntimeError(
                                tr("GPU照合結果の形式が不正です（各点は12要素が必要です）。")
                            ) from exc
                        raise RuntimeError(
                            tr("GPU照合結果の形式が不正です（各点は6要素が必要です）。")
                        ) from exc
                    if progressive_active:
                        # Stages have their own boundary policy; final IC-GN
                        # is unbounded and must not be filtered as a target
                        # search. Twelve-column rows also preserve rejected
                        # fallback points for parabola/gaussian.
                        self._store_provider_icgn_rows(
                            provider_array, n, poi0, displacements, new_poi, scores,
                            boundary_score=float("nan"), max_iter=self.params.icgn_max_iter)
                        accepted = (provider_array[:, 10] == 0) | (provider_array[:, 10] == 1)
                        dtype = poi0.dtype if poi0.dtype.kind == "f" else np.float64
                        displacements[accepted] = (
                            provider_array[accepted, 3:5].astype(dtype) - poi0[accepted])
                        affine_grads = None
                        metadata = self.execution_record.get("progressive", {})
                        progressive_subset_size = np.asarray(metadata["selected_subset_sizes"], dtype=np.uint32)
                        progressive_frame_diagnostics = dict(metadata["diagnostics"])
                        self._progressive_last_diagnostics = progressive_frame_diagnostics
                    elif use_icgn:
                        # IC-GN was requested from the provider and the CPU
                        # IC-GN was skipped, so only 12-column IC-GN rows are
                        # stored.  Six-column rows would hold an integer peak
                        # with three-point refinement and are rejected.
                        # The retry pass of the CPU path stores 0.0 for every
                        # rejected point; the plain path stores NaN for peaks
                        # on the configured search boundary.
                        affine_grads = self._store_provider_icgn_rows(
                            provider_array,
                            n, poi0, displacements, new_poi, scores,
                            boundary_score=(
                                0.0 if bool(getattr(self.params, "icgn_seed_retry", False))
                                else float("nan")
                            ),
                            max_iter=self.params.icgn_max_iter,
                        )
                        if not bool(getattr(self.params, "icgn_seed_retry", False)):
                            # Without the retry pass the CPU collects no
                            # affine gradients; keep the same behaviour.
                            affine_grads = None
                    else:
                        self._store_provider_rows(
                            provider_array, n, poi0, displacements, new_poi,
                            scores, half, ss, sr, H, W,
                        )
                else:
                    if use_icgn:
                        # IC-GN rows are read only through match_rows; the
                        # tuples of match() carry six values.
                        raise RuntimeError(
                            tr("GPU照合結果の形式が不正です（各点は12要素が必要です）。")
                        )
                    provider_rows = self._zncc_provider.match(
                        curr,
                        subpixel_method=spm,
                    )
                    row_count = 0
                    for expected_idx, raw_row in enumerate(provider_rows):
                        row = tuple(raw_row)
                        if len(row) != 6:
                            raise RuntimeError(
                                tr("GPU照合結果の形式が不正です（各点は6要素が必要です）。")
                            )
                        raw_idx, du, dv, cx, cy, sc = row
                        try:
                            idx = int(raw_idx)
                        except (TypeError, ValueError, OverflowError) as exc:
                            raise RuntimeError(
                                tr("GPU照合結果の点番号が不正です。")
                            ) from exc
                        if idx != expected_idx or idx >= n or raw_idx != idx:
                            raise RuntimeError(
                                tr("GPU照合結果の点番号または順序が不正です。")
                            )
                        try:
                            du, dv, cx, cy, sc = (
                                float(du), float(dv), float(cx),
                                float(cy), float(sc),
                            )
                        except (TypeError, ValueError, OverflowError) as exc:
                            raise RuntimeError(
                                tr("GPU照合結果に数値でない値が含まれています。")
                            ) from exc
                        if not np.all(np.isfinite((du, dv, cx, cy, sc))):
                            raise RuntimeError(
                                tr("GPU照合結果に数値でない値が含まれています。")
                            )
                        if self._match_center_on_search_boundary(
                                float(poi0[idx, 0]), float(poi0[idx, 1]),
                                cx, cy, half, ss, sr, H, W):
                            displacements[idx] = [np.nan, np.nan]
                            scores[idx] = np.nan
                            row_count += 1
                            continue
                        displacements[idx] = [
                            cx - poi0[idx, 0],
                            cy - poi0[idx, 1],
                        ]
                        new_poi[idx] = [cx, cy]
                        scores[idx] = sc
                        row_count += 1
                    if row_count != n:
                        raise RuntimeError(
                            tr("GPU照合結果の点数が参照画像の格子点数と一致しません。")
                        )
                gpu_done = True
            cpu_rows = None
            if sequential_context is not None:
                cpu_rows = self._match_cpu_points("sequential", sequential_context)
                # A failed process batch retries these points against the same
                # prepared image/search map, using the ordinary thread policy.
                if self._cpu_point_executor is None:
                    pool = self._get_pool()
            if cpu_rows is not None:
                self._check_cpu_point_cancellation()
                for idx, du, dv, cx, cy, sc in cpu_rows:
                    if np.isfinite(cx):
                        displacements[idx] = [cx - poi0[idx, 0], cy - poi0[idx, 1]]
                        new_poi[idx] = [cx, cy]
                    else:
                        displacements[idx] = [np.nan, np.nan]
                    scores[idx] = sc
            elif gpu_done:
                pass
            elif pool is None or n < 32:
                # Serial execution
                for i in range(n):
                    out = _tpl_job(i)
                    if out is None:
                        continue
                    idx, du, dv, cx, cy, sc = out
                    # NOTE: Displacement is reported as "current position -
                    # original grid = accumulated" (so it does not become an
                    # increment under update_reference).
                    # NOTE: On IC-GN rejection (NaN), new_poi is left
                    # unmodified, keeping the previous value (derived from
                    # poi0) (does not contaminate update_reference tracking).
                    # Displacements remain NaN; correction is a separate optional step.
                    if np.isfinite(cx):
                        displacements[idx] = [cx - poi0[idx, 0], cy - poi0[idx, 1]]
                        new_poi[idx] = [cx, cy]
                    else:
                        displacements[idx] = [np.nan, np.nan]
                    scores[idx] = sc
            else:
                # Parallel execution: splits the subsets into contiguous-
                # range chunks and submits "1 chunk = 1 task". Because
                # ThreadPoolExecutor.map **ignores** chunksize and creates a
                # future per item, submit/lock overhead proportional to the
                # subset count can be significant. Chunking reduces submissions
                # from n to roughly n_workers*4. cv2.matchTemplate inside each
                # chunk releases the GIL, so it still runs in parallel across
                # threads. Writing the results happens on the main thread
                # (the consumer of pool.map).
                n_chunks = min(n, max(1, self._n_workers * 4))
                bounds = np.linspace(0, n, n_chunks + 1).astype(int)
                ranges = [(int(bounds[c]), int(bounds[c + 1]))
                          for c in range(n_chunks) if bounds[c + 1] > bounds[c]]

                def _tpl_chunk(rng):
                    lo, hi = rng
                    acc = []
                    for i in range(lo, hi):
                        r = _tpl_job(i)
                        if r is not None:
                            acc.append(r)
                    return acc

                for chunk_out in pool.map(_tpl_chunk, ranges):
                    for idx, du, dv, cx, cy, sc in chunk_out:
                        # NOTE: Reports accumulated displacement (current position - original grid)
                        # NOTE: IC-GN rejection (NaN) leaves new_poi unmodified (does not contaminate tracking) + outputs NaN.
                        if np.isfinite(cx):
                            displacements[idx] = [cx - poi0[idx, 0], cy - poi0[idx, 1]]
                            new_poi[idx] = [cx, cy]
                        else:
                            displacements[idx] = [np.nan, np.nan]
                        scores[idx] = sc

            if progressive_records is not None:
                progressive_subset_size = np.zeros(n, dtype=np.uint32)
                for point_index, record in enumerate(progressive_records):
                    if record is not None and record.selected_subset_size is not None:
                        progressive_subset_size[point_index] = np.uint32(
                            record.selected_subset_size
                        )
                    elif (
                        np.all(np.isfinite(displacements[point_index]))
                        and np.isfinite(scores[point_index])
                    ):
                        # The progressive start failed, but the unchanged
                        # ordinary target-subset fallback supplied this value.
                        progressive_subset_size[point_index] = np.uint32(ss)
                target_successful = sum(
                    bool(record is not None and record.success)
                    for record in progressive_records
                )
                retained_larger = sum(
                    bool(
                        record is not None
                        and not record.success
                        and record.selected_subset_size is not None
                    )
                    for record in progressive_records
                )
                progressive_successful = target_successful + retained_larger
                fallback_count = n - progressive_successful
                expansions = sum(
                    int(record.boundary_expansion_count)
                    for record in progressive_records if record is not None
                )
                fallback_reasons: Dict[str, int] = {}
                fallback_successful = 0
                for point_index, record in enumerate(progressive_records):
                    if (
                        record is not None
                        and (
                            record.success
                            or record.selected_subset_size is not None
                        )
                    ):
                        continue
                    reason = "missing_progressive_record" if record is None else record.status
                    fallback_reasons[reason] = (
                        fallback_reasons.get(reason, 0) + 1
                    )
                    if (
                        np.all(np.isfinite(displacements[point_index]))
                        and np.isfinite(scores[point_index])
                    ):
                        fallback_successful += 1
                progressive_frame_diagnostics = {
                    "point_count": int(n),
                    "progressive_success_count": int(progressive_successful),
                    "target_subset_success_count": int(target_successful),
                    "intermediate_subset_return_count": int(retained_larger),
                    "single_pass_fallback_count": int(fallback_count),
                    "single_pass_fallback_success_count": int(fallback_successful),
                    "single_pass_fallback_failure_count": int(
                        fallback_count - fallback_successful
                    ),
                    "boundary_expansion_count": int(expansions),
                    "fallback_reasons": fallback_reasons,
                }
                if progressive_icgn_attempted is not None:
                    refinement_attempts = int(
                        np.count_nonzero(progressive_icgn_attempted)
                    )
                    refinement_successes = int(
                        np.count_nonzero(progressive_icgn_succeeded)
                    )
                    progressive_frame_diagnostics.update({
                        "icgn_refinement_attempt_count": refinement_attempts,
                        "icgn_refinement_success_count": refinement_successes,
                        "icgn_refinement_retained_count": (
                            refinement_attempts - refinement_successes
                        ),
                    })
                self._progressive_last_diagnostics = progressive_frame_diagnostics
                logger.debug(
                    "Progressive subset matching: success=%d fallback=%d "
                    "retained_larger=%d boundary_expansions=%d",
                    progressive_successful, fallback_count, retained_larger, expansions,
                )

        sequential_reference = (
            self.params.update_reference
            and not self.params.adaptive_reference
        )
        if sequential_reference:
            self._check_cpu_point_cancellation()
            if (self._sequential_lost is None
                    or self._sequential_lost.shape != (n,)):
                self._sequential_lost = np.zeros(n, dtype=bool)
            # The whole image becomes the next reference, so a point that
            # left its neighbours has no earlier template to return to.
            sequential_steps = np.where(
                np.all(np.isfinite(displacements), axis=1, keepdims=True),
                new_poi - self._poi, np.nan)
            jumps = self._detect_tracking_jumps(sequential_steps)
            if jumps is not None:
                displacements[jumps[0]] = [np.nan, np.nan]
                self._tracking_review["held"] += int(jumps[0].sum())
            self._sequential_lost |= ~np.all(
                np.isfinite(displacements), axis=1
            )
            if np.any(self._sequential_lost):
                displacements[self._sequential_lost] = [np.nan, np.nan]
                scores[self._sequential_lost] = np.nan
                # A numerical match at a later frame cannot establish that it
                # belongs to the previously lost material point.
                new_poi[self._sequential_lost] = self._poi[
                    self._sequential_lost
                ]

        if self.params.global_motion_comp and updated_reference and global_accepted:
            accepted_points = np.all(np.isfinite(displacements), axis=1)
            if self.params.adaptive_reference:
                # Below T_min, adaptive mode can return a finite *held*
                # displacement. It is not a successful current-image match.
                accepted_points &= (self._a_fail == 0) & ~self._a_lost
            if np.any(accepted_points):
                self._gm_material_coordinates[accepted_points] = np.linalg.solve(
                    matrix[:, :2], (new_poi[accepted_points] - matrix[:, 2]).T).T

        # Reference renewal is independent of how the search was predicted.
        if (self.params.update_reference
                and not self.params.adaptive_reference):
            self._ref = curr
            self._poi = new_poi
            self._icgn_precomp = None   # the reference changed (unused in this mode, but cleared for hygiene)

        if stateful_updates is not None:
            self._gpu_last_update_mask = stateful_updates.copy()
            self._gpu_template_epochs += stateful_updates.astype(np.int64)
            self._zncc_provider.update_stateful(
                state=self._gpu_state_snapshot(update_mask=stateful_updates),
                frame_index=self._gpu_frame_index,
                from_epoch=self._gpu_state_epoch, to_epoch=self._gpu_state_epoch + 1)
            # Only an acknowledged update makes the next frame executable.
            self._gpu_state_epoch += 1
            self._gpu_frame_index += 1

        # Selected strain measure from grid differentiation or affine gradients
        # (least-squares plane fit if strain_window>=3, otherwise legacy np.gradient)
        gs = self._grid_shape
        u = displacements[:, 0].reshape(gs)
        v = displacements[:, 1].reshape(gs)
        step = float(self.params.step_size)

        # NOTE: Reshapes the collected IC-GN affine gradients into the grid
        # shape (non-None only on the collection path). Kept in DICResult
        # (rejected points NaN); when strain_source="icgn_affine", these
        # gradients are converted to the selected strain measure. None where it
        # was not collected.
        aff_dudx = aff_dudy = aff_dvdx = aff_dvdy = None
        if affine_grads is not None:
            aff_dudx = affine_grads[:, 0].reshape(gs)
            aff_dudy = affine_grads[:, 1].reshape(gs)
            aff_dvdx = affine_grads[:, 2].reshape(gs)
            aff_dvdy = affine_grads[:, 3].reshape(gs)

        strain_source = str(getattr(self.params, "strain_source", "grid"))
        use_p_strain = (strain_source == "icgn_affine" and affine_grads is not None)
        if strain_source == "icgn_affine" and affine_grads is None:
            raise RuntimeError(tr("IC-GNの変位勾配を取得できませんでした。解析設定を確認してください。"))

        if use_p_strain:
            # IC-GN affine-gradient strain: passes the affine gradients directly to
            # strain_tensor_from_gradients (supports every strain measure via
            # F=I+grad(u)). Grid smoothing/window/regularization are not applied.
            # The nominal local footprint is the subset width.
            # Rejected points pass through as NaN.
            exx, eyy, exy = strain_tensor_from_gradients(
                aff_dudx, aff_dudy, aff_dvdx, aff_dvdy,
                params_strain_measure(self.params),
            )
            jacobian = inplane_jacobian_from_gradients(
                aff_dudx, aff_dudy, aff_dvdx, aff_dvdy
            )
        else:
            exx, eyy, exy, jacobian = strain_fields_and_jacobian_from_displacement(
                u, v, step,
                measure=params_strain_measure(self.params),
                displacement_smoothing_sigma=self.params.displacement_smoothing_sigma,
                strain_window=self.params.strain_window,
                disp_reg_lambda=self.params.disp_reg_lambda,
            )

        result_poi = new_poi
        result = DICResult(
            displacements=displacements.reshape(gs + (2,)),
            correlation=scores.reshape(gs),
            exx=exx,
            eyy=eyy,
            exy=exy,
            grid_x=result_poi[:, 0].reshape(gs),
            grid_y=result_poi[:, 1].reshape(gs),
            backend=self.name,
            affine_dudx=aff_dudx,
            affine_dudy=aff_dudy,
            affine_dvdx=aff_dvdx,
            affine_dvdy=aff_dvdy,
            strain_from_affine=use_p_strain,
            inplane_jacobian=jacobian,
            progressive_diagnostics=(
                None if progressive_frame_diagnostics is None
                else {
                    **progressive_frame_diagnostics,
                    "fallback_reasons": dict(
                        progressive_frame_diagnostics["fallback_reasons"]
                    ),
                }
            ),
            progressive_subset_size=(
                None if progressive_subset_size is None
                else progressive_subset_size.reshape(gs)
            ),
        )
        if rematch_context is not None:
            from .correlation_rematch import prepare_rematch_evidence
            (rematch_ref, coefficients, precomputations, poi0, sr, icgn,
             second) = rematch_context
            result.rematch_evidence = prepare_rematch_evidence(
                result, backend=self, ref=rematch_ref, current=curr,
                coefficients=coefficients, precomputations=precomputations,
                poi0=poi0, subset_size=ss, search_radius=sr, icgn=icgn,
                detector_threshold=self.params.rematch_outlier_threshold,
                detector_epsilon=self.params.rematch_outlier_epsilon,
                is_cancelled=getattr(self, "_cancellation_check", None),
                second_derivatives=second,
            )
        return result


# ============================================================
# muDIC backend (full-field B-spline DIC)
# ============================================================

class muDICBackend(DICBackend):
    """
    Full-field DIC using the muDIC library.

    Raises ImportError if muDIC is not installed.
    Runs muDIC on each reference/current pair. The reference stays fixed
    unless update_reference selects sequential reference updates.
    Reference: Olufsen, Andersen & Fagerholt (2020),
    https://doi.org/10.1016/j.softx.2019.100391.

    NOTE
    ----
    muDIC is designed to analyze a whole stack in one batch, but this
    adapts it to the existing frame-by-frame architecture by invoking it
    per frame pair.
    """

    def __init__(self, params: DICParameters) -> None:
        self.params = params
        self._ref: Optional[np.ndarray] = None
        self._roi: Optional[Tuple[int, int, int, int]] = None
        self._initial_node_positions: Optional[np.ndarray] = None
        self._current_node_positions: Optional[np.ndarray] = None

        try:
            import muDIC as _md
            self._md = _md
        except ImportError as exc:
            raise ImportError(
                tr("muDIC がインストールされていません。\n詳細マニュアル §8 のインストール手順を実行してください。")
            ) from exc

    @property
    def name(self) -> str:
        return "muDIC/Global"

    @staticmethod
    def _validate_moving_nodes(nodes: np.ndarray, image_shape: tuple) -> None:
        """Require a finite control-point hull inside the actual image.

        A B-spline surface lies inside its control-point hull.  This is a
        conservative sufficient condition: a curved surface can remain in
        the image even when one of its exterior controls does not.  Do not
        clamp controls or substitute pixels outside the camera image.
        """
        coordinates = np.asarray(nodes, dtype=np.float64)
        if (coordinates.ndim != 2 or coordinates.shape[0] != 2
                or not np.all(np.isfinite(coordinates))):
            raise RuntimeError(tr("muDICの変形メッシュが不正になりました。\n解析範囲またはフレーム範囲を見直してください。"))
        height, width = image_shape[:2]
        # Permit arithmetic noise at a pixel-centre boundary, not real
        # extrapolation beyond the image.
        epsilon = 1.0e-9
        if (np.any(coordinates[0] < -epsilon)
                or np.any(coordinates[0] > width - 1 + epsilon)
                or np.any(coordinates[1] < -epsilon)
                or np.any(coordinates[1] > height - 1 + epsilon)):
            raise RuntimeError(tr("muDICのメッシュの制御点が画像範囲を外れました。\n画像内に収まる解析範囲またはフレーム範囲を選んでください。"))

    def _run_moving_mesh_pair(self, dic_input):
        """Use muDIC's solver with image coordinates and full camera images.

        muDIC's ordinary pair correlator crops with an unchecked padding
        slice.  Moving a valid mesh near an image edge can make that slice
        negative.  The underlying solver also accepts the full image, for
        which local image coordinates are the original pixel coordinates.
        No global library function is patched here.
        """
        from muDIC.solver.correlate import correlate, correlate_frames
        from .mudic_reference import moving_reference_generator

        settings = self._md.DICAnalysis(dic_input).get_input()
        failures = []

        def full_image_correlator(nodes, image, reference, current_settings):
            try:
                increment, intensities, converged = correlate_frames(
                    nodes, current_settings.mesh, image, reference,
                    current_settings,
                )
                updated = nodes + increment
                if converged:
                    self._validate_moving_nodes(updated, image.shape)
                return updated, intensities, converged
            except Exception as exc:
                # correlate() logs and suppresses correlator exceptions.
                # Preserve explicit image-domain errors for the caller.
                failures.append(exc)
                raise

        try:
            positions, references, intensities = correlate(
                settings, full_image_correlator, moving_reference_generator(),
            )
        except Exception as exc:
            raise RuntimeError(tr("muDICの変形メッシュと画像の対応を計算できませんでした。\n解析範囲またはフレーム間隔を見直してください。")) from exc
        if failures:
            raise failures[0]
        return self._md.DICOutput(
            positions[:, 0, :].T, positions[:, 1, :].T, settings,
            ref_stack=references, Ic_stack=intensities,
        )

    @staticmethod
    def _to_gray(img: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()

    @staticmethod
    def _sample_rectilinear_field(
        field: np.ndarray,
        grid_x: np.ndarray,
        grid_y: np.ndarray,
        query_x: np.ndarray,
        query_y: np.ndarray,
    ) -> np.ndarray:
        """Bilinearly sample a vector field defined on a rectilinear grid.

        Points outside the pairwise muDIC grid are returned as NaN.  That is
        preferable to silently extrapolating a material point that has left
        the sequential-analysis ROI.
        """
        values = np.asarray(field, dtype=np.float64)
        x_axis = np.nanmedian(np.asarray(grid_x, dtype=np.float64), axis=0)
        y_axis = np.nanmedian(np.asarray(grid_y, dtype=np.float64), axis=1)
        if (values.ndim != 3 or values.shape[-1] != 2
                or values.shape[:2] != (y_axis.size, x_axis.size)
                or x_axis.size < 2 or y_axis.size < 2
                or not np.all(np.isfinite(x_axis))
                or not np.all(np.isfinite(y_axis))):
            return np.full(np.asarray(query_x).shape + (2,), np.nan, dtype=np.float64)
        if x_axis[0] > x_axis[-1]:
            x_axis = x_axis[::-1]
            values = values[:, ::-1, :]
        if y_axis[0] > y_axis[-1]:
            y_axis = y_axis[::-1]
            values = values[::-1, :, :]
        if np.any(np.diff(x_axis) <= 0) or np.any(np.diff(y_axis) <= 0):
            return np.full(np.asarray(query_x).shape + (2,), np.nan, dtype=np.float64)

        qx = np.asarray(query_x, dtype=np.float64)
        qy = np.asarray(query_y, dtype=np.float64)
        valid = (np.isfinite(qx) & np.isfinite(qy)
                 & (qx >= x_axis[0]) & (qx <= x_axis[-1])
                 & (qy >= y_axis[0]) & (qy <= y_axis[-1]))
        ix = np.clip(np.searchsorted(x_axis, qx, side="right") - 1,
                     0, x_axis.size - 2)
        iy = np.clip(np.searchsorted(y_axis, qy, side="right") - 1,
                     0, y_axis.size - 2)
        x0 = x_axis[ix]; x1 = x_axis[ix + 1]
        y0 = y_axis[iy]; y1 = y_axis[iy + 1]
        tx = (qx - x0) / (x1 - x0)
        ty = (qy - y0) / (y1 - y0)
        f00 = values[iy, ix]
        f10 = values[iy, ix + 1]
        f01 = values[iy + 1, ix]
        f11 = values[iy + 1, ix + 1]
        sampled = (
            f00 * ((1.0 - tx) * (1.0 - ty))[..., None]
            + f10 * (tx * (1.0 - ty))[..., None]
            + f01 * ((1.0 - tx) * ty)[..., None]
            + f11 * (tx * ty)[..., None]
        )
        sampled[~valid] = np.nan
        return sampled

    @staticmethod
    def _grid_axes_are_transposed(
        grid_x: np.ndarray,
        grid_y: np.ndarray,
    ) -> bool:
        """Return whether x changes by rows and y changes by columns.

        SHINARI's result contract stores x along columns and y along rows.
        muDIC 0.2.x returns B-spline field samples in the opposite array-axis
        order, while older field layouts and test doubles may already use the
        SHINARI order.  Detect the layout from the undeformed coordinates so
        every downstream path receives one consistent orientation.
        """
        gx = np.asarray(grid_x, dtype=np.float64)
        gy = np.asarray(grid_y, dtype=np.float64)
        if gx.ndim != 2 or gy.shape != gx.shape:
            return False

        def median_step(values: np.ndarray, axis: int) -> float:
            if values.shape[axis] < 2:
                return 0.0
            differences = np.abs(np.diff(values, axis=axis))
            finite = differences[np.isfinite(differences)]
            return float(np.median(finite)) if finite.size else 0.0

        canonical = median_step(gx, 1) + median_step(gy, 0)
        transposed = median_step(gx, 0) + median_step(gy, 1)
        return transposed > canonical

    def set_reference(
        self,
        image: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        # NOTE: Preprocessing for the DIC computation (applied at the same entry point as OpenCVBackend)
        self._ref = preprocess_for_dic(self._to_gray(image), self.params)
        self._roi = roi
        self._initial_node_positions = None
        self._current_node_positions = None

    def process_frame(self, image: np.ndarray) -> DICResult:
        if self._ref is None:
            raise RuntimeError(tr("set_reference() を先に呼び出してください。"))

        md = self._md
        cur_gray = self._to_gray(image)
        # Match the reference dtype before preprocessing, as the local
        # backend does. In particular, a float averaged reference must not
        # skip CLAHE while the corresponding integer current frame uses it.
        if cur_gray.dtype != self._ref.dtype:
            if self._ref.dtype == np.uint8:
                raise ValueError(tr("参照画像は 8bit ですが、解析画像の画素の型は {dtype} です。同じ型の画像を渡してください。").format(dtype=cur_gray.dtype))
            cur_gray = cur_gray.astype(self._ref.dtype, copy=False)
        cur_gray = preprocess_for_dic(cur_gray, self.params)

        # Build a 2-frame stack (reference + current frame)
        image_stack = md.image_stack_from_list(
            [self._ref.astype(np.float64), cur_gray.astype(np.float64)]
        )

        h, w = self._ref.shape
        x0, y0, rw, rh = self._roi if self._roi else (0, 0, w, h)

        # Mesh generation
        mesher = md.Mesher(
            deg_e=self.params.b_spline_order,
            deg_n=self.params.b_spline_order,
            type="spline",
        )
        mesh = mesher.mesh(
            image_stack,
            Xc1=float(x0), Xc2=float(x0 + rw - 1),
            Yc1=float(y0), Yc2=float(y0 + rh - 1),
            n_elx=self.params.n_elements_x,
            n_ely=self.params.n_elements_y,
            GUI=False,
        )

        initial_nodes = None
        if self.params.update_reference:
            if cur_gray.shape != self._ref.shape:
                raise ValueError(tr("muDICの解析画像と参照画像のサイズが一致しません。"))
            if self._current_node_positions is not None:
                mesh.xnodes = self._current_node_positions[0].copy()
                mesh.ynodes = self._current_node_positions[1].copy()
            pair_nodes = np.asarray([mesh.xnodes, mesh.ynodes], dtype=np.float64)
            self._validate_moving_nodes(pair_nodes, self._ref.shape)
            initial_nodes = (
                pair_nodes.copy() if self._initial_node_positions is None
                else self._initial_node_positions.copy()
            )

        # Run the DIC analysis
        dic_input = md.DICInput(
            mesh,
            image_stack,
            maxit=int(self.params.mudic_max_iter),
            noconvergence="break",
            # muDIC 0.2.x only leaves a failed target frame out of xnodesT
            # when internals are stored. Without this flag, a solver exception
            # can masquerade as a converged zero-displacement result.
            store_internals=True,
        )
        dic_input.tol = float(self.params.mudic_tol)
        if self.params.update_reference:
            results = self._run_moving_mesh_pair(dic_input)
        else:
            results = md.DICAnalysis(dic_input).run()

        # With noconvergence="break", a failed current frame is absent from
        # the output.  Do not turn that into a plausible-looking result.
        result_frames = int(np.asarray(results.xnodesT).shape[-1])
        if result_frames < 2:
            raise RuntimeError(tr("muDICが現在のフレームで収束しませんでした。"))

        current_nodes = None
        if self.params.update_reference:
            current_nodes = np.asarray(
                [results.xnodesT[:, -1], results.ynodesT[:, -1]],
                dtype=np.float64,
            )
            self._validate_moving_nodes(current_nodes, cur_gray.shape)
            # Evaluate the SAME material coordinates relative to the first
            # image, not the deformed previous frame.  Only coords/disp/F
            # are used from this cumulative output; its residuals would not
            # describe the adjacent-image optimization.
            results = md.DICOutput(
                np.column_stack([initial_nodes[0], current_nodes[0]]),
                np.column_stack([initial_nodes[1], current_nodes[1]]),
                dic_input,
            )

        # Field post-processing
        # coords/disp : [n_elms, 2,    ny, nx, n_frames]
        # strain      : [n_elms, 2, 2, ny, nx, n_frames]
        #
        # NOTE: The returned array shape depends on the muDIC version and
        # element type. We explicitly request B-spline elements above so the
        # GUI's degree and seed settings are effective. Dynamic reconstruction
        # below also remains compatible with legacy Q4-shaped output.
        fields = md.Fields(results, seed=self.params.mudic_seed, upscale=1)
        coords_all = fields.coords()        # (n_elms, 2,    ny, nx, n_frames)
        disp_all   = fields.disp()          # (n_elms, 2,    ny, nx, n_frames)
        deformation_all = fields.F()        # (n_elms, 2, 2, ny, nx, n_frames)

        # The analysis target is the last frame (the "current" side of image_stack = [reference, current])
        frame_idx = coords_all.shape[-1] - 1
        n_elms = coords_all.shape[0]
        ny, nx = coords_all.shape[2], coords_all.shape[3]

        if n_elms == 1:
            # Single evaluation grid (normal for the requested B-spline surface)
            gx  = np.ascontiguousarray(coords_all[0, 0, :, :, frame_idx])
            gy  = np.ascontiguousarray(coords_all[0, 1, :, :, frame_idx])
            u_f = np.ascontiguousarray(disp_all[0, 0, :, :, frame_idx])
            v_f = np.ascontiguousarray(disp_all[0, 1, :, :, frame_idx])
            du_dx = np.ascontiguousarray(
                deformation_all[0, 0, 0, :, :, frame_idx] - 1.0)
            du_dy = np.ascontiguousarray(
                deformation_all[0, 0, 1, :, :, frame_idx])
            dv_dx = np.ascontiguousarray(
                deformation_all[0, 1, 0, :, :, frame_idx])
            dv_dy = np.ascontiguousarray(
                deformation_all[0, 1, 1, :, :, frame_idx] - 1.0)
        else:
            # Legacy multi-element layout: tile an n_elx x n_ely mosaic.
            # The per-element sample grid uses the actual (ny, nx).
            n_elx = self.params.n_elements_x
            n_ely = self.params.n_elements_y
            rows, cols = n_ely * ny, n_elx * nx
            gx  = np.zeros((rows, cols)); gy  = np.zeros((rows, cols))
            u_f = np.zeros((rows, cols)); v_f = np.zeros((rows, cols))
            du_dx = np.full((rows, cols), np.nan)
            du_dy = np.full((rows, cols), np.nan)
            dv_dx = np.full((rows, cols), np.nan)
            dv_dy = np.full((rows, cols), np.nan)
            for ely_i in range(n_ely):
                for elx_i in range(n_elx):
                    elm_id = ely_i * n_elx + elx_i
                    if elm_id >= n_elms:
                        continue
                    rs, cs = ely_i * ny, elx_i * nx
                    gx[rs:rs+ny, cs:cs+nx]  = coords_all[elm_id, 0, :, :, frame_idx]
                    gy[rs:rs+ny, cs:cs+nx]  = coords_all[elm_id, 1, :, :, frame_idx]
                    u_f[rs:rs+ny, cs:cs+nx] = disp_all[elm_id, 0, :, :, frame_idx]
                    v_f[rs:rs+ny, cs:cs+nx] = disp_all[elm_id, 1, :, :, frame_idx]
                    du_dx[rs:rs+ny, cs:cs+nx] = (
                        deformation_all[elm_id, 0, 0, :, :, frame_idx] - 1.0)
                    du_dy[rs:rs+ny, cs:cs+nx] = (
                        deformation_all[elm_id, 0, 1, :, :, frame_idx])
                    dv_dx[rs:rs+ny, cs:cs+nx] = (
                        deformation_all[elm_id, 1, 0, :, :, frame_idx])
                    dv_dy[rs:rs+ny, cs:cs+nx] = (
                        deformation_all[elm_id, 1, 1, :, :, frame_idx] - 1.0)

        # muDIC 0.2.x exposes B-spline samples as [x-index, y-index].  The
        # rest of SHINARI uses [row(y), column(x)].  Without normalizing here,
        # sequential transport treats both coordinate axes as constant and
        # turns the accumulated field (and its strain) entirely into NaN.
        reference_x = gx - u_f
        reference_y = gy - v_f
        if self._grid_axes_are_transposed(reference_x, reference_y):
            gx = gx.T
            gy = gy.T
            u_f = u_f.T
            v_f = v_f.T
            du_dx = du_dx.T
            du_dy = du_dy.T
            dv_dx = dv_dx.T
            dv_dy = dv_dy.T

        measure = params_strain_measure(self.params)
        exx, eyy, exy = strain_tensor_from_gradients(
            du_dx, du_dy, dv_dx, dv_dy, measure)
        jacobian = inplane_jacobian_from_gradients(
            du_dx, du_dy, dv_dx, dv_dy)
        if self.params.update_reference and (
                not np.all(np.isfinite(jacobian))
                or np.any(jacobian <= 0.0)):
            raise RuntimeError(tr("muDICの変形メッシュが不正になりました。\n解析範囲またはフレーム範囲を見直してください。"))

        postprocess_requested = (
            float(self.params.displacement_smoothing_sigma) > 0.0
            or int(self.params.strain_window) >= 3
            or float(self.params.disp_reg_lambda) > 0.0
        )
        preserve_spline_gradient = not postprocess_requested

        result = DICResult(
            displacements=np.stack([u_f, v_f], axis=-1),
            # muDIC 0.2.x does not expose a per-point correlation/quality
            # field.  NaN means unavailable; 1.0 would imply a perfect match.
            correlation=np.full(exx.shape, np.nan, dtype=np.float64),
            exx=exx, eyy=eyy, exy=exy,
            grid_x=gx, grid_y=gy,
            backend=self.name,
            affine_dudx=(du_dx if preserve_spline_gradient else None),
            affine_dudy=(du_dy if preserve_spline_gradient else None),
            affine_dvdx=(dv_dx if preserve_spline_gradient else None),
            affine_dvdy=(dv_dy if preserve_spline_gradient else None),
            # Legacy name: this also denotes muDIC's analytical B-spline
            # gradient so later measure conversion keeps the same derivative.
            strain_from_affine=preserve_spline_gradient,
            inplane_jacobian=jacobian,
        )
        if postprocess_requested:
            result = recompute_result_strain_measure(
                result,
                measure,
                step=float(self.params.step_size),
                displacement_smoothing_sigma=float(
                    self.params.displacement_smoothing_sigma
                ),
                strain_window=int(self.params.strain_window),
                disp_reg_lambda=float(self.params.disp_reg_lambda),
                source_measure=measure,
                force_recompute=True,
            )
        if self.params.update_reference:
            # Commit image and mesh together only after all computation and
            # validation succeeded. A failed frame must not advance either.
            self._initial_node_positions = initial_nodes
            self._current_node_positions = current_nodes.copy()
            self._ref = cur_gray
        return result


# ============================================================
# Facade: DICEngine
# ============================================================

class DICEngine:
    """
    A facade that automatically selects a backend based on DICParameters.method.

    Usage example::

        params = DICParameters(method="TplMatch", subset_size=21, step_size=10)
        engine = DICEngine(params)
        engine.set_reference_image(ref_frame, roi=(100, 100, 400, 300))
        result: DICResult = engine.process_frame(next_frame)
    """

    def __init__(
        self,
        params: Optional[DICParameters] = None,
        *,
        zncc_provider: Optional[ZNCCMatchProvider] = None,
    ) -> None:
        self.params = params or DICParameters()
        validate_active_dic_method(self.params)
        # DICParameters is mutable, so a caller that edited the progressive
        # mapping after construction must not bypass unsupported-mode or
        # geometry checks.
        validate_progressive_parameters(self.params)
        if intensity_mode_is_native(self.params):
            unsupported = []
            if self.params.preprocess_clahe:
                unsupported.append("preprocess_clahe")
            if self.params.preprocess_static_layer:
                unsupported.append("preprocess_static_layer")
            if unsupported:
                raise ValueError(tr("元の値のままの解析は、次の設定にまだ対応していません: {settings}").format(settings=", ".join(unsupported)))
        self._backend: DICBackend = self._build_backend(
            self.params,
            zncc_provider=zncc_provider,
        )

    @staticmethod
    def _build_backend(
        params: DICParameters,
        *,
        zncc_provider: Optional[ZNCCMatchProvider] = None,
    ) -> DICBackend:
        if params.method == "muDIC":
            if zncc_provider is not None:
                raise ValueError(
                    tr("明示的なGPU照合はTplMatchバックエンド専用です。")
                )
            return muDICBackend(params)
        return OpenCVBackend(
            params,
            zncc_provider=zncc_provider,
        )

    def set_reference_image(
        self,
        image: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        """Set an image reference; roi is (x column, y row, width, height) in pixels."""
        self._backend.set_reference(image, roi)

    def set_cancellation_check(self, check: Optional[Callable[[], bool]]) -> None:
        """Observe stop requests during optional rematch preparation.

        The sequence owner must discard a frame after its stop request.
        This hook does not turn a partial frame into a valid result.
        """
        self._backend._cancellation_check = check

    def set_cpu_execution_context(
        self, *, frame_count: int | None, worker_limit: int | None = None,
        memory_budget_bytes: int | None = None,
    ) -> None:
        """Supply a sequence's resource budget without changing its settings.

        Omitted context preserves the existing per-call backend behavior, as
        used by optimizers and fixed-reference frame workers.
        """
        setter = getattr(self._backend, "set_cpu_execution_context", None)
        if setter is not None:
            setter(frame_count=frame_count, worker_limit=worker_limit,
                   memory_budget_bytes=memory_budget_bytes)

    def process_frame(
        self, image: np.ndarray, *, global_motion_transform: Optional[np.ndarray | GlobalMotionEstimate] = None,
    ) -> DICResult:
        """Analyze original images, optionally using an image-prepass search map.

        Without a supplied matrix, GMC tracks successive calls automatically.
        Sequence owners with skipped/reordered frames must prepare the image
        trajectory in chronological order and supply its reference-to-frame
        2x3 matrix. With reference updates, use GlobalMotionEstimate records
        from prepare_global_motion(include_status=True), so a held prediction
        cannot be mistaken for a successful current-image track. Prediction
        affects search centres only, never adds to measured displacement.
        """
        if global_motion_transform is None:
            return self._backend.process_frame(image)
        return self._backend.process_frame(image, global_motion_transform=global_motion_transform)

    @property
    def last_search_centres(self) -> Optional[np.ndarray]:
        """Detached material-point search positions used by the last GMC frame."""
        value = getattr(self._backend, "last_search_centres", None)
        return None if value is None else value.copy()

    @property
    def last_global_motion_diagnostics(self) -> Optional[Dict[str, Any]]:
        """Return the most recent image-tracking outcome, when GMC is active."""
        value = getattr(self._backend, "last_global_motion_diagnostics", None)
        return None if value is None else dict(value)

    def close(self) -> None:
        """Release resources held by the backend (e.g. ThreadPool).

        For OpenCVBackend this shuts down the parallel worker pool.
        For backends without a close, such as muDIC, this is a no-op.
        """
        close_fn = getattr(self._backend, "close", None)
        if callable(close_fn):
            close_fn()

    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def intensity_normalization(self) -> Optional[Dict[str, Any]]:
        """Return the reference mapping, when the selected backend uses one."""
        return getattr(self._backend, "intensity_normalization", None)

    @property
    def last_icgn_candidate_diagnostics(self) -> Optional[Dict[str, Any]]:
        """Return frame-local candidate diagnostics; these are not persisted."""
        return getattr(self._backend, "last_icgn_candidate_diagnostics", None)

    @property
    def last_progressive_diagnostics(self) -> Dict[str, Any]:
        """Return progressive/fallback counts for the most recent frame."""
        value = getattr(self._backend, "last_progressive_diagnostics", {})
        detached = dict(value)
        reasons = detached.get("fallback_reasons")
        if isinstance(reasons, dict):
            detached["fallback_reasons"] = dict(reasons)
        return detached

    @property
    def execution_record(self) -> Dict[str, Any]:
        """Return a detached record from an explicit execution provider."""
        value = getattr(self._backend, "execution_record", {})
        return dict(value) if isinstance(value, dict) else {}
