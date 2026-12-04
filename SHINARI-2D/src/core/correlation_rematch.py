"""Prepare image-only replacements for every initially flagged point.

Only the fixed-reference CPU IC-GN collection path prepares evidence here;
project I/O and the correction stage validate it, and the IC-GN candidate
switch reuses ``_distinct_peaks``.  The
existing correction stage decides whether to use a proposal after its own NMT
test.  Images, coefficients and response maps never enter the result payload.
"""

from __future__ import annotations

import hashlib
import json
import re

import cv2
import numpy as np
from scipy.ndimage import label, maximum_filter, map_coordinates

POLICY_ID = "all-flagged-top3-image-zncc-reclassify-v3"
LEGACY_POLICY_ID = "fixed-support-halfplanes-global-gap-v2"

SCHEMA = 3
MAX_CANDIDATES = 5
SEED_GLOBAL = 1
SEED_PRIOR_PEAK = 2
SEED_PRIOR_DIRECT = 3
MAX_POINTS = 128
SCORE_MARGIN = 1e-4
MIN_MOVE = 1.0
_SOURCE_FIELDS = (
    "displacements", "correlation", "grid_x", "grid_y",
    "affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy",
)
_ARRAYS_V1 = {
    "point_index": ("i", 8, ()),
    "candidate_uv": ("f", 8, (2,)),
    "candidate_corr": ("f", 8, ()),
    "candidate_affine": ("f", 8, (4,)),
    "candidate_rank": ("u", 1, ()),
    "score_gain": ("f", 8, ()),
    "separated_gap": ("f", 8, ()),
}


_ARRAYS_V2 = {**{k: v for k, v in _ARRAYS_V1.items() if k != "separated_gap"},
    "candidate_rank": ("i", 4, ()), "candidate_slot": ("u", 1, ()),
    "seed_kind": ("u", 1, ()), "seed_uv": ("f", 8, (2,))}
_ARRAYS_V3 = {
    "point_index": ("i", 8, ()),
    "candidate_uv": ("f", 8, (2,)),
    "candidate_corr": ("f", 8, ()),
    "candidate_affine": ("f", 8, (4,)),
    "candidate_rank": ("u", 1, ()),
    "original_corr": ("f", 8, ()),
    "original_valid": ("u", 1, ()),
}
_PROCESSED_ARRAYS_V3 = {
    "processed_index": ("i", 8, ()),
    "reference_xy": ("f", 8, (2,)),
}


def source_digest(result) -> str:
    """Hash numerical source identity, independent of dtype/NaN payload/order.

    Float32-to-float64 project promotion is lossless. Canonical float64 also
    makes contiguous and strided views identical; strain is intentionally not
    included because changing only the strain definition retains the evidence.
    """
    digest = hashlib.sha256()
    for name in _SOURCE_FIELDS:
        digest.update(name.encode("ascii") + b"\0")
        value = getattr(result, name, None)
        if value is None:
            digest.update(b"none\0")
            continue
        array = np.array(value, dtype="<f8", order="C", copy=True)
        digest.update(json.dumps(list(array.shape)).encode("ascii") + b"\0")
        array[array == 0.0] = 0.0
        array[np.isnan(array)] = np.nan
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _warp_positions(uv, affine, half):
    # Affine coordinate extrema occur at rectangle corners. Include the
    # centre as well to make the intended full-warp comparison explicit.
    # IC-GN matches every subset pixel but judges a warp valid when the inner
    # (ss-2)^2 pixels lie inside the image (_icgn_refine), so the corners are
    # at +/-(half-1).
    r = half - 1
    xy = np.array([[0, 0], [-r, -r], [-r, r], [r, -r], [r, r]], dtype=np.float64)
    a = np.asarray(affine, dtype=np.float64).reshape(2, 2) + np.eye(2)
    return xy @ a.T + np.asarray(uv, dtype=np.float64)


def _geometry_valid(reference_xy, uv, affine, subset_size, search_radius, image_shape):
    uv = np.asarray(uv, dtype=np.float64)
    affine = np.asarray(affine, dtype=np.float64)
    if uv.shape != (2,) or affine.shape != (4,):
        return False
    if not np.isfinite(uv).all() or not np.isfinite(affine).all():
        return False
    jac = (1 + affine[0]) * (1 + affine[3]) - affine[1] * affine[2]
    if not np.isfinite(jac) or jac <= 0:
        return False
    h, w = image_shape
    half = subset_size // 2
    x, y = reference_xy
    mx, my = np.asarray(reference_xy) + uv
    sx0, sx1 = max(0, x - half - search_radius), min(w, x + half + search_radius + 1)
    sy0, sy1 = max(0, y - half - search_radius), min(h, y + half + search_radius + 1)
    if sx1 - sx0 - subset_size + 1 <= 1 or sy1 - sy0 - subset_size + 1 <= 1:
        return False
    # A physical image edge can be a visible match. A configured search edge
    # (including an IC-GN step beyond it) cannot establish an interior peak.
    bounds = (
        (mx, sx0 + half, sx1 - half - 1, x - half - search_radius < 0, x + half + search_radius + 1 > w),
        (my, sy0 + half, sy1 - half - 1, y - half - search_radius < 0, y + half + search_radius + 1 > h),
    )
    for value, lo, hi, clipped_lo, clipped_hi in bounds:
        if (not clipped_lo and value <= lo + 1e-6) or (not clipped_hi and value >= hi - 1e-6):
            return False
    warped = _warp_positions(uv, affine, half) + np.asarray(reference_xy)
    return bool(
        np.isfinite(warped).all()
        and np.all((warped[:, 0] >= 0) & (warped[:, 0] <= w - 1))
        and np.all((warped[:, 1] >= 0) & (warped[:, 1] <= h - 1))
    )


def candidate_geometry_valid(result, index, uv, affine, evidence) -> bool:
    """Recheck a proposal in its eventual output representation."""
    try:
        metadata = evidence["metadata"]
        if evidence.get("schema") == 3:
            processed = evidence["processed_index"]
            position = int(np.searchsorted(processed, index))
            if position >= len(processed) or int(processed[position]) != index:
                return False
            reference = np.rint(evidence["reference_xy"][position])
            return _geometry_valid(reference, uv, affine, metadata["subset_size"],
                                   metadata["search_radius"], metadata["image_shape"])
        old_uv = np.asarray(result.displacements).reshape(-1, 2)[index]
        reference = np.rint([
            np.asarray(result.grid_x).ravel()[index] - float(old_uv[0]),
            np.asarray(result.grid_y).ravel()[index] - float(old_uv[1]),
        ])
        if not np.isfinite(reference).all():
            return False
        return _geometry_valid(
            reference, uv, affine, metadata["subset_size"],
            metadata["search_radius"], metadata["image_shape"],
        )
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        return False


def _valid_metadata(metadata, n, grid_size, schema=1):
    if not isinstance(metadata, dict):
        return False
    # JSON-only bounded metadata is also safe to persist without pickle.
    if len(json.dumps(metadata, allow_nan=False)) > 8192:
        return False
    if metadata.get("backend") != "cpu" or metadata.get("interpolation") not in ("bspline3", "bspline5"):
        return False
    if (metadata.get("solver") != "icgn"
            or metadata.get("seed_retry") is not True
            or metadata.get("fallback") != "nan"
            or metadata.get("fixed_reference") is not True):
        return False
    for name in ("subset_size", "search_radius", "max_iterations", "max_points", "eligible", "processed", "truncated", "proposed"):
        if type(metadata.get(name)) is not int:
            return False
    ss = metadata["subset_size"]
    if ss < 5 or ss % 2 != 1 or metadata["search_radius"] < 1 or metadata["max_iterations"] < 1:
        return False
    shape = metadata.get("image_shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 2 or any(type(x) is not int or x < ss for x in shape):
        return False
    if metadata["max_points"] != MAX_POINTS or not (0 <= metadata["processed"] <= MAX_POINTS) or not (0 <= n <= metadata["processed"] * (1 if schema == 1 else MAX_CANDIDATES)):
        return False
    if not (metadata["processed"] <= metadata["eligible"] <= grid_size):
        return False
    if metadata["truncated"] != metadata["eligible"] - metadata["processed"] or metadata["proposed"] != n:
        return False
    if metadata.get("detector_threshold") != 2.0 or metadata.get("detector_epsilon") != 0.1:
        return False
    return bool(
        np.isfinite(metadata.get("tolerance", np.nan)) and metadata["tolerance"] >= 0
        and np.isfinite(metadata.get("reject_threshold", np.nan))
        and -1 <= metadata["reject_threshold"] <= 1
    )


def validate_evidence(evidence, result) -> bool:
    """Fail closed for malformed, stale or geometrically invalid evidence.

    Resource errors are not converted into an absent optional feature.
    """
    try:
        if isinstance(evidence, dict) and type(evidence.get("schema")) is int and evidence["schema"] == 3:
            return _validate_v3(evidence, result)
        if not isinstance(evidence, dict) or type(evidence.get("schema")) is not int or evidence["schema"] not in (1, 2):
            return False
        shape = np.asarray(result.correlation).shape
        if len(shape) != 2 or np.asarray(result.displacements).shape != shape + (2,):
            return False
        if any(np.asarray(getattr(result, name)).shape != shape for name in ("grid_x", "grid_y")):
            return False
        grid_shape = evidence.get("grid_shape")
        if not isinstance(grid_shape, (tuple, list)) or len(grid_shape) != 2 or any(type(x) is not int for x in grid_shape) or tuple(grid_shape) != shape:
            return False
        signature = evidence.get("source_digest")
        if not isinstance(signature, str) or re.fullmatch(r"[0-9a-f]{64}", signature) is None or signature != source_digest(result):
            return False
        indices = evidence.get("point_index")
        if not isinstance(indices, np.ndarray) or indices.ndim != 1:
            return False
        n = len(indices)
        schema = evidence["schema"]
        if n > MAX_POINTS * (1 if schema == 1 else MAX_CANDIDATES) or not _valid_metadata(evidence.get("metadata"), n, int(np.prod(shape)), schema):
            return False
        for name, (kind, size, tail) in (_ARRAYS_V1 if schema == 1 else _ARRAYS_V2).items():
            value = evidence.get(name)
            if not isinstance(value, np.ndarray) or value.dtype.kind != kind or value.dtype.itemsize != size or value.shape != (n,) + tail:
                return False
            if not np.isfinite(value).all():
                return False
        if n and (indices[0] < 0 or indices[-1] >= np.prod(shape) or np.any(np.diff(indices) <= (0 if schema == 1 else -1))):
            return False
        if schema == 2:
            metadata = evidence["metadata"]
            unique, counts = np.unique(indices, return_counts=True)
            if (metadata.get("policy_id") != LEGACY_POLICY_ID
                    or type(metadata.get("max_candidates")) is not int
                    or metadata["max_candidates"] != MAX_CANDIDATES
                    or type(metadata.get("proposed_points")) is not int
                    or metadata["proposed_points"] != len(unique)
                    or len(unique) > metadata["processed"] or np.any(counts > MAX_CANDIDATES)):
                return False
            slots, kinds, ranks = (evidence[name] for name in ("candidate_slot", "seed_kind", "candidate_rank"))
            if (np.any(slots >= MAX_CANDIDATES) or np.any((kinds < 1) | (kinds > 3))
                    or np.any((kinds == SEED_PRIOR_DIRECT) & (ranks != 0))
                    or np.any((kinds != SEED_PRIOR_DIRECT) & (ranks < 1))
                    or np.any((kinds == SEED_GLOBAL) & (ranks > 3))):
                return False
            if len(set(zip(indices.tolist(), slots.tolist()))) != n:
                return False
        score = evidence["candidate_corr"]
        if np.any((score < -1) | (score > 1) | (score < evidence["metadata"]["reject_threshold"])):
            return False
        if schema == 1 and np.any((evidence["candidate_rank"] < 1) | (evidence["candidate_rank"] > 3)):
            return False
        gain = score - np.asarray(result.correlation).ravel()[indices].astype(np.float64)
        if not np.isfinite(gain).all() or (schema == 1 and np.any(gain <= SCORE_MARGIN)):
            return False
        if not np.allclose(evidence["score_gain"], gain, rtol=0, atol=1e-12) or (schema == 1 and np.any(evidence["separated_gap"] <= SCORE_MARGIN)):
            return False
        if schema == 1 and np.any(evidence["separated_gap"] > gain + 1e-12):
            return False
        raw_uv = np.asarray(result.displacements).reshape(-1, 2)[indices]
        if not np.isfinite(raw_uv).all() or (schema == 1 and np.any(np.linalg.norm(evidence["candidate_uv"] - raw_uv, axis=1) < MIN_MOVE)):
            return False
        for name in _SOURCE_FIELDS[4:]:
            value = getattr(result, name, None)
            if value is None or np.asarray(value).shape != shape or not np.isfinite(np.asarray(value).ravel()[indices]).all():
                return False
        return all(candidate_geometry_valid(result, int(index), evidence["candidate_uv"][j], evidence["candidate_affine"][j], evidence) for j, index in enumerate(indices))
    except (TypeError, ValueError, KeyError, IndexError, OverflowError):
        return False


def _distinct_peaks(response, limit=3):
    """Local maxima first, plateaus once, then Chebyshev radius-3 exclusion."""
    response = np.asarray(response)
    finite = np.isfinite(response)
    safe = np.where(finite, response, -np.inf)
    maxima = finite & (safe == maximum_filter(safe, size=3, mode="constant", cval=-np.inf))
    components, count = label(maxima, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        return []
    flat = np.flatnonzero(maxima)
    _, first = np.unique(components.ravel()[flat], return_index=True)
    representatives = flat[first]
    ordered = sorted(representatives, key=lambda i: (-float(response.ravel()[i]), int(i)))
    peaks = []
    for index in ordered:
        y, x = divmod(int(index), response.shape[1])
        if any(max(abs(x - px), abs(y - py)) <= 3 for px, py in peaks):
            continue
        peaks.append((x, y))
        if len(peaks) == limit:
            break
    return peaks


def _validate_v3(evidence, result):
    from .correction import detect_outliers_nmt

    if set(evidence) != ({"schema", "source_digest", "grid_shape", "metadata"}
                         | set(_ARRAYS_V3) | set(_PROCESSED_ARRAYS_V3)):
        return False
    shape = np.asarray(result.correlation).shape
    if (len(shape) != 2 or np.asarray(result.displacements).shape != shape + (2,)
            or any(np.asarray(getattr(result, name)).shape != shape for name in ("grid_x", "grid_y"))):
        return False
    grid_shape = evidence.get("grid_shape")
    if (not isinstance(grid_shape, (tuple, list)) or len(grid_shape) != 2
            or any(type(x) is not int for x in grid_shape) or tuple(grid_shape) != shape):
        return False
    if evidence.get("source_digest") != source_digest(result):
        return False
    metadata = evidence.get("metadata")
    if not isinstance(metadata, dict) or len(json.dumps(metadata, allow_nan=False)) > 8192:
        return False
    if (metadata.get("policy_id") != POLICY_ID or metadata.get("backend") != "cpu"
            or metadata.get("interpolation") not in ("bspline3", "bspline5")
            or metadata.get("solver") != "icgn" or metadata.get("seed_retry") is not True
            or metadata.get("fallback") != "nan" or metadata.get("fixed_reference") is not True):
        return False
    for key in ("subset_size", "search_radius", "max_iterations", "eligible", "processed", "truncated", "proposed", "max_candidates"):
        if type(metadata.get(key)) is not int:
            return False
    ss = metadata["subset_size"]
    image_shape = metadata.get("image_shape")
    if (ss < 5 or ss % 2 != 1 or metadata["search_radius"] < 1 or metadata["max_iterations"] < 1
            or not isinstance(image_shape, (list, tuple)) or len(image_shape) != 2
            or any(type(x) is not int or x < ss for x in image_shape)):
        return False
    for key in ("tolerance", "reject_threshold", "detector_threshold", "detector_epsilon"):
        if not np.isfinite(metadata.get(key, np.nan)):
            return False
    coordinate_dtypes = metadata.get("coordinate_dtypes")
    if (not isinstance(coordinate_dtypes, list) or len(coordinate_dtypes) != 3
            or any(code not in ("f4", "f8") for code in coordinate_dtypes)):
        return False
    if (metadata["tolerance"] < 0 or not -1 <= metadata["reject_threshold"] <= 1
            or metadata["detector_threshold"] <= 0 or metadata["detector_epsilon"] <= 0
            or metadata["max_candidates"] != 3 or metadata["truncated"] != 0
            or not 0 <= metadata["processed"] == metadata["eligible"] <= int(np.prod(shape))):
        return False
    n, processed_n = metadata["proposed"], metadata["processed"]
    if not 0 <= n <= processed_n:
        return False
    for specs, length in ((_ARRAYS_V3, n), (_PROCESSED_ARRAYS_V3, processed_n)):
        for name, (kind, size, tail) in specs.items():
            array = evidence.get(name)
            if (not isinstance(array, np.ndarray) or array.dtype != np.dtype(kind + str(size))
                    or array.shape != (length,) + tail
                    or not np.isfinite(array).all()):
                return False
    processed = evidence["processed_index"]
    indices = evidence["point_index"]
    for array in (processed, indices):
        if len(array) and (array[0] < 0 or array[-1] >= np.prod(shape) or np.any(np.diff(array) <= 0)):
            return False
    flags = detect_outliers_nmt(result.u, result.v, threshold=metadata["detector_threshold"],
                               epsilon=metadata["detector_epsilon"])
    if not np.array_equal(processed, np.flatnonzero(flags.ravel())) or not np.isin(indices, processed).all():
        return False
    reference = evidence["reference_xy"]
    if (np.any(reference[:, 0] < 0) or np.any(reference[:, 0] >= image_shape[1])
            or np.any(reference[:, 1] < 0) or np.any(reference[:, 1] >= image_shape[0])):
        return False
    # Finite raw coordinates bind stored reference centres independently of the
    # candidate warp. Missing raw components have explicit prepared centres.
    raw_uv = np.asarray(result.displacements, dtype=np.float64).reshape(-1, 2)[processed]
    tracked = np.column_stack((np.asarray(result.grid_x, dtype=np.float64).ravel()[processed],
                               np.asarray(result.grid_y, dtype=np.float64).ravel()[processed]))
    finite = np.isfinite(raw_uv) & np.isfinite(tracked)
    if not _reference_coordinates_match(reference, tracked, raw_uv, finite, coordinate_dtypes):
        return False
    if any(getattr(result, name, None) is None or np.asarray(getattr(result, name)).shape != shape for name in _SOURCE_FIELDS[4:]):
        return False
    scores, original, valid = (evidence[name] for name in ("candidate_corr", "original_corr", "original_valid"))
    if (np.any((scores < metadata["reject_threshold"]) | (scores > 1) | (scores < -1))
            or np.any((original < -1) | (original > 1)) or np.any(valid > 1)
            or np.any((valid == 0) & (original != -1))
            or np.any((valid == 1) & ((original < metadata["reject_threshold"]) | (scores <= original)))
            or np.any((evidence["candidate_rank"] < 1) | (evidence["candidate_rank"] > 3))):
        return False
    return all(candidate_geometry_valid(result, int(index), evidence["candidate_uv"][row],
                                        evidence["candidate_affine"][row], evidence)
               for row, index in enumerate(indices))


def evidence_covers_outliers(evidence, outlier_mask):
    """Whether every current flagged point received an image attempt."""
    return (evidence.get("schema") == 3 and
            np.isin(np.flatnonzero(np.asarray(outlier_mask).ravel()), evidence["processed_index"]).all())


def _reference_coordinates_match(reference, tracked, uv, finite, coordinate_dtypes):
    """Bind exact reference centres within source-coordinate rounding bounds.

    Persisted float32 measurements may be losslessly promoted to float64. The
    generating operand precision therefore lives in metadata, not in the loaded
    array dtype. Each bound is the sum of the two operand half-ULPs and the
    float64 subtraction half-ULP, evaluated independently for x and y.
    """
    reconstructed = tracked - uv
    bound = np.zeros_like(reference, dtype=np.float64)
    for component in range(2):
        for values, code in ((uv[:, component], coordinate_dtypes[0]),
                             (tracked[:, component], coordinate_dtypes[component + 1])):
            represented = values.astype(np.dtype(code))
            selected = finite[:, component]
            if not np.array_equal(represented.astype(np.float64)[selected], values[selected]):
                return False
            safe_operand = np.where(selected, represented, 0)
            bound[:, component] += .5 * np.spacing(np.abs(safe_operand)).astype(np.float64)
    bound += .5 * np.spacing(np.abs(np.where(finite, reconstructed, 0)))
    return bool(np.all(np.isfinite(bound[finite]))
                and np.all(np.abs(reference[finite] - reconstructed[finite]) <= bound[finite]))


def _original_score(precomp, coefficients, center, uv, affine, interp, second=None):
    """Evaluate the unchanged original warp on the exact IC-GN pixel domain.

    ``second`` holds the six second derivatives (d2u/dx2, d2u/dxdy, d2u/dy2,
    d2v/dx2, d2v/dxdy, d2v/dy2) of a quadratic IC-GN solution, None for affine.
    """
    from .dic_engine import icgn_bspline_order

    if precomp is None or precomp[-1]:
        return None
    xi, eta, _, _, f_zm, f_norm, half, _ = precomp
    wx = center[0] + xi + uv[0] + affine[0] * xi + affine[1] * eta
    wy = center[1] + eta + uv[1] + affine[2] * xi + affine[3] * eta
    if second is not None:
        uxx, uxy, uyy, vxx, vxy, vyy = (float(value) for value in second)
        wx = wx + 0.5 * uxx * xi * xi + uxy * xi * eta + 0.5 * uyy * eta * eta
        wy = wy + 0.5 * vxx * xi * xi + vxy * xi * eta + 0.5 * vyy * eta * eta
    h, w = coefficients.shape
    # The validity rule of _icgn_refine: the inner (ss-2)^2 pixels inside the image.
    side = 2 * int(half) + 1
    inner_x = wx.reshape(side, side)[1:-1, 1:-1]
    inner_y = wy.reshape(side, side)[1:-1, 1:-1]
    if (not np.isfinite(wx).all() or not np.isfinite(wy).all()
            or inner_x.min() < 0 or inner_x.max() > w - 1
            or inner_y.min() < 0 or inner_y.max() > h - 1):
        return None
    g = map_coordinates(coefficients, (wy, wx), order=icgn_bspline_order(interp),
                        mode="mirror", prefilter=False)
    g_zm = g - g.mean()
    g_norm = float(np.sqrt(np.sum(g_zm * g_zm)))
    if not np.isfinite(g_norm) or g_norm < 1e-6 or not np.isfinite(f_norm) or f_norm < 1e-6:
        return None
    diff = f_zm / f_norm - g_zm / g_norm
    score = 1.0 - 0.5 * float(np.sum(diff * diff))
    return score if np.isfinite(score) else None


def prepare_rematch_evidence(result, *, backend, ref, current, coefficients,
                             precomputations, poi0, subset_size, search_radius, icgn,
                             detector_threshold=2.0, detector_epsilon=0.1,
                             is_cancelled=None, second_derivatives=None):
    """Compare the original and three refined peaks for all flagged points.

    No spatial or polynomial prior participates in image selection. Exact
    score ties retain the original, then the earlier integer peak. Preparation
    never changes raw numerical arrays, including when the original is missing.
    Cancellation is checked between points and discards the entire evidence.
    The caller must also discard the interrupted frame.

    With the quadratic IC-GN shape function (``icgn[5]``) the candidates are
    refined with it and ``second_derivatives`` ((N, 6), NaN where missing)
    completes each original warp for its score.
    """
    from .correction import detect_outliers_nmt
    from .dic_engine import _icgn_moved_from_start, icgn_settings_shape, icgn_shape_is_quadratic

    shape_function = icgn_settings_shape(icgn)
    quadratic = icgn_shape_is_quadratic(shape_function)
    second = None
    if quadratic:
        # Without them each original warp would be scored as affine, lower
        # than its own refinement, and the candidates would be favoured.
        if second_derivatives is None:
            raise ValueError("A quadratic IC-GN result needs its second derivatives")
        second = np.asarray(second_derivatives, dtype=np.float64).reshape(-1, 6)

    if is_cancelled is not None and is_cancelled():
        return None

    shape = result.correlation.shape
    uv = np.asarray(result.displacements).reshape(-1, 2)
    affine = np.column_stack([np.asarray(getattr(result, name)).ravel() for name in _SOURCE_FIELDS[4:]])
    poi0 = np.asarray(poi0, dtype=np.float64).reshape(-1, 2)
    if poi0.shape != uv.shape or not np.isfinite(poi0).all():
        raise ValueError("Finite original reference centres are required for every grid point")
    if not np.isfinite(detector_threshold) or detector_threshold <= 0 or not np.isfinite(detector_epsilon) or detector_epsilon <= 0:
        raise ValueError("Positive finite outlier settings are required")
    coordinate_dtypes = []
    for value in (result.displacements, result.grid_x, result.grid_y):
        dtype = np.asarray(value).dtype
        if dtype.kind != "f" or dtype.itemsize not in (4, 8):
            raise ValueError("Reference coordinates require float32 or float64 source arrays")
        coordinate_dtypes.append("f" + str(dtype.itemsize))
    flags = detect_outliers_nmt(result.u, result.v, threshold=detector_threshold, epsilon=detector_epsilon)
    indices = np.flatnonzero(flags.ravel())
    metadata = {
        "backend": "cpu", "interpolation": icgn[3], "max_iterations": int(icgn[0]),
        "solver": "icgn", "seed_retry": True, "fallback": "nan", "fixed_reference": True,
        "tolerance": float(icgn[1]), "reject_threshold": float(icgn[2]),
        "subset_size": int(subset_size), "search_radius": int(search_radius),
        "image_shape": list(current.shape), "detector_threshold": float(detector_threshold),
        "detector_epsilon": float(detector_epsilon), "eligible": len(indices),
        "processed": len(indices), "truncated": 0, "proposed": 0,
        "max_candidates": 3, "policy_id": POLICY_ID,
        "coordinate_dtypes": coordinate_dtypes,
    }
    if quadratic:
        # Affine evidence keeps its earlier keys.
        metadata["shape_function"] = shape_function
    rows = []
    h, w = current.shape
    half = subset_size // 2
    for i in indices:
        if is_cancelled is not None and is_cancelled():
            return None
        center = poi0[i]
        tx, ty = (int(round(float(v))) for v in center)
        template = ref[ty - half:ty + half + 1, tx - half:tx + half + 1]
        if template.shape != (subset_size, subset_size):
            continue
        sy0, sy1 = max(0, ty - half - search_radius), min(h, ty + half + search_radius + 1)
        sx0, sx1 = max(0, tx - half - search_radius), min(w, tx + half + search_radius + 1)
        patch = current[sy0:sy1, sx0:sx1]
        if patch.shape[0] < subset_size or patch.shape[1] < subset_size:
            continue
        precomp = (precomputations[i] if precomputations is not None
                   else backend._icgn_precompute_at(ref, tx, ty, subset_size,
                                                    *((shape_function,) if quadratic else ())))
        if precomp is None or precomp[-1]:
            continue
        original_score = None
        original_second = None
        if quadratic:
            # A missing original has no second derivatives; its score is
            # not used (the geometry test below fails on its NaN warp).
            original_second = (second[i] if second is not None
                               and np.isfinite(second[i]).all() else np.zeros(6))
        if _geometry_valid((tx, ty), uv[i], affine[i], subset_size, search_radius, current.shape):
            score = _original_score(precomp, coefficients, center, uv[i], affine[i], icgn[3],
                                    original_second)
            if score is not None and -1 <= score <= 1 and score >= icgn[2]:
                original_score = float(score)
        response = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
        candidates = []
        for rank, peak in enumerate(_distinct_peaks(response, limit=3), 1):
            if backend._peak_on_response_boundary(response, peak,
                image_clipped_left=(tx - half - search_radius < 0),
                image_clipped_right=(tx + half + search_radius + 1 > w),
                image_clipped_top=(ty - half - search_radius < 0),
                image_clipped_bottom=(ty + half + search_radius + 1 > h)):
                continue
            x0, y0 = sx0 + peak[0] + half, sy0 + peak[1] + half
            du, dv, ux, uy, vx, vy, score, usable = backend._icgn_refine(
                precomp, coefficients, float(x0), float(y0), (0.0,) * 6,
                icgn[0], icgn[1], icgn[3])
            # Each peak is a start matched in this image, as on the analysis paths.
            usable = usable and not _icgn_moved_from_start(du, dv, (0.0,) * 6)
            candidate_uv = np.array([x0 + du - center[0], y0 + dv - center[1]], dtype=np.float64)
            candidate_affine = np.array([ux, uy, vx, vy], dtype=np.float64)
            if (not usable or not np.isfinite(score) or not -1 <= score <= 1 or score < icgn[2]
                    or not _geometry_valid((tx, ty), candidate_uv, candidate_affine, subset_size, search_radius, current.shape)):
                continue
            candidates.append((candidate_uv, candidate_affine, float(score), rank))
        if candidates:
            winner = min(candidates, key=lambda candidate: (-candidate[2], candidate[3]))
            if original_score is None or winner[2] > original_score:
                rows.append((int(i), *winner, -1.0 if original_score is None else original_score,
                             int(original_score is not None)))
    # A cancelled frame must never carry a partial coverage claim.
    if is_cancelled is not None and is_cancelled():
        return None
    n = len(rows)
    metadata["proposed"] = n
    return {
        "schema": SCHEMA, "source_digest": source_digest(result),
        "grid_shape": list(shape), "metadata": metadata,
        "processed_index": indices.astype(np.int64),
        "reference_xy": poi0[indices].copy(),
        "point_index": np.array([r[0] for r in rows], dtype=np.int64),
        "candidate_uv": np.array([r[1] for r in rows], dtype=np.float64).reshape(n, 2),
        "candidate_affine": np.array([r[2] for r in rows], dtype=np.float64).reshape(n, 4),
        "candidate_corr": np.array([r[3] for r in rows], dtype=np.float64),
        "candidate_rank": np.array([r[4] for r in rows], dtype=np.uint8),
        "original_corr": np.array([r[5] for r in rows], dtype=np.float64),
        "original_valid": np.array([r[6] for r in rows], dtype=np.uint8),
    }
