"""CPU-owned reference state on the worker wire; no CUDA import or conversion."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping

import numpy as np

SCHEMA_VERSION = 1
ROW_COLUMNS = ("point_id", "found", "position_x", "position_y", "score",
               "translation_zncc", "u", "v", "dudx", "dudy", "dvdx", "dvdy",
               "status", "iterations")
ROW_WIDTH = len(ROW_COLUMNS)
# A quadratic IC-GN session (icgn shape "quadratic") appends
# the six second derivatives of each accepted warp; a peak-fit row has zero
# there and a row without a solution NaN. The engine reads them for the
# carry-over, where they continue the next image's start. Its start_warps
# then hold twelve values per point: (u, v, du/dx, du/dy, dv/dx, dv/dy)
# followed by the same six second derivatives. The shape is part of the
# icgn init object and of the parameter signature, and every array's exact
# shape is checked on both sides, so SCHEMA_VERSION stays 1.
QUADRATIC_ROW_COLUMNS = ROW_COLUMNS + ("d2udx2", "d2udxdy", "d2udy2",
                                       "d2vdx2", "d2vdxdy", "d2vdy2")
QUADRATIC_ROW_WIDTH = len(QUADRATIC_ROW_COLUMNS)
AFFINE_WARP_WIDTH = 6
QUADRATIC_WARP_WIDTH = 12
WARP_WIDTHS = (AFFINE_WARP_WIDTH, QUADRATIC_WARP_WIDTH)
ARRAY_KEYS = ("templates", "reference_centers", "search_centers", "offsets",
              "point_ids", "template_epochs", "active", "lost", "update_mask",
              "self_maps", "template_valid", "start_warps", "has_start",
              "research_below", "template_rings", "template_edges")
# IC-GN matches every template pixel; its gradient at the template edge uses
# the pixels just outside the template, cut from the same image:
# template_rings[i] holds the column left and the column right of template i
# (top to bottom), then the row above and the row below it (left to right).
# template_edges[i] has a bit for each side outside the image (1 left,
# 2 right, 4 top, 8 bottom); that ring side is zero and the derivative
# across it is zero. Worker 0.10.0 added these two arrays; the exact key
# set below rejects a state without them, so the schema version is unchanged.
MODES = ("fixed", "sequential", "adaptive", "carryover")
# Carry-over (mode "carryover", a fixed reference) sends each point's start
# with every frame, together with the search centre: start_warps (u, v,
# du/dx, du/dy, dv/dx, dv/dy relative to the reference centre, followed by
# the six second derivatives for a quadratic IC-GN) is used where
# has_start is 1, and a carried IC-GN solution whose ZNCC is below
# research_below is searched as well (NaN: never). The other modes keep these
# three arrays as initialized. Column 5 ("translation_zncc") of a carry-over
# row holds instead how the row was obtained, as below.
CARRY_FRAME_KEYS = ("start_warps", "has_start", "research_below")
CARRY_FAILED = 0
CARRY_FROM_START = 1      # IC-GN accepted from the carried start
CARRY_FROM_SEARCH = 2     # IC-GN accepted after the integer search
CARRY_PEAK_FIT = 3        # parabola/Gaussian peak fit (no IC-GN)
CARRY_FALLBACK_FIT = 4    # IC-GN rejected; icgn_fallback="parabola" peak fit
# Progressive subset reduction combined with the carry-over (worker 0.14.0,
# the order of the product's _match_progressive_carryover_point) marks the
# rows of its chain with two more kinds, numbered as in the product. Only such
# a session returns them; every other carry-over session returns kinds 0-4.
CARRY_FROM_PROGRESSIVE = 5          # the progressive chain, refined by IC-GN or peak fit
CARRY_PROGRESSIVE_FALLBACK_FIT = 6  # chain IC-GN rejected; icgn_fallback="parabola" keeps the chain's value
CARRY_KINDS = (CARRY_FAILED, CARRY_FROM_START, CARRY_FROM_SEARCH, CARRY_PEAK_FIT,
               CARRY_FALLBACK_FIT)
PROGRESSIVE_CARRY_KINDS = CARRY_KINDS + (CARRY_FROM_PROGRESSIVE, CARRY_PROGRESSIVE_FALLBACK_FIT)
# Such a session also returns, with each match, one int32 row per point about
# its chain (the product's _ChainOutcome), from which the engine counts the
# selected subset sizes and the progressive diagnostics. The row width and
# the layout of the other arrays do not change, so SCHEMA_VERSION stays 1.
# The client fills the record with CHAIN_UNSET before a match; a value left
# there fails the match (validate_chain_record).
#   chain_ran            1 when the chain ran for the point (the product's
#                        outcome is not None), else 0 and the row is all zero
#   selected_subset      the last accepted subset size, 0 when the first failed
#   target_reached       1 when the chain accepted the target (last) size
#   stop_reason          CHAIN_REASON_* of the stage that stopped the chain
#                        short of the target; 0 when it reached the target
#   boundary_expansions  the point's retries with a wider radius after a peak
#                        on the search boundary (later stages only)
#   flags                CHAIN_ICGN_ATTEMPTED etc. (IC-GN only; else 0)
CHAIN_COLUMNS = ("chain_ran", "selected_subset", "target_reached", "stop_reason",
                 "boundary_expansions", "flags")
CHAIN_WIDTH = len(CHAIN_COLUMNS)
CHAIN_DTYPE = np.dtype("int32")
CHAIN_UNSET = -1
# Stage failures, named as progressive_backend's stages and the product's
# progressive_dic.match_seeded_subset name them.
CHAIN_REASON_NONE = 0
CHAIN_REASON_OUTSIDE_IMAGE = 1
CHAIN_REASON_FLAT = 2
CHAIN_REASON_CAPTURE = 3
CHAIN_REASON_SEARCH_BOUNDARY = 4
CHAIN_REASON_NONFINITE = 5
CHAIN_REASON_PEAK_CAPTURE = 6
CHAIN_REASON_NAMES = {
    CHAIN_REASON_OUTSIDE_IMAGE: "full_search_domain_outside_image",
    CHAIN_REASON_FLAT: "reference_subset_is_flat",
    CHAIN_REASON_CAPTURE: "local_search_exceeds_capture_bounds",
    CHAIN_REASON_SEARCH_BOUNDARY: "best_peak_on_search_boundary",
    CHAIN_REASON_NONFINITE: "nonfinite_subpixel_peak",
    CHAIN_REASON_PEAK_CAPTURE: "subpixel_peak_exceeds_capture_bounds",
}
CHAIN_ICGN_ATTEMPTED = 1  # the selected subset was refined by IC-GN
CHAIN_ICGN_ACCEPTED = 2   # that refinement passed the IC-GN gate (kind 5)
CHAIN_RETAINED = 4        # rejected; icgn_fallback="parabola" kept the chain's value (kind 6)
# Rejected and missing ("nan"); the neighbour-seeded retry may solve the
# point, because its target template is not degenerate (the product's
# retryable of such a row, whatever the status of the rejected refinement).
CHAIN_RETRYABLE = 8
CHAIN_FLAG_MASK = (CHAIN_ICGN_ATTEMPTED | CHAIN_ICGN_ACCEPTED | CHAIN_RETAINED
                   | CHAIN_RETRYABLE)
# The reference part of a carry-over state cannot change after init: the
# reference image and grid stay those of the first image, and an update must
# keep update_mask zero. Since worker 0.12.0 both sides therefore transfer and
# acknowledge it once. At init the full state is written and acknowledged as
# in the other modes, and each side computes carry_static_digest over the
# CARRY_STATIC_KEYS arrays. Every carry-over match and update then copies,
# validates and acknowledges only the CARRY_PER_FRAME_KEYS arrays, whose
# digest is chained to that static digest (carry_frame_ack). The worker keeps
# its own frozen copy of the reference part; a host whose reference part
# differs from it gives a different ACK, which fails the call explicitly.
# The ARRAY_KEYS wire layout and SCHEMA_VERSION are unchanged.
# Progressive reduction combined with the carry-over (worker 0.14.0) adds no
# reference block: its session cuts the templates of the other subset sizes,
# and the warped templates, from the reference image sent at init, and fails
# at init unless that image gives the submitted templates byte for byte
# (ProgressiveCarryoverSession._check_reference_binding).
CARRY_STATIC_KEYS = ("templates", "template_rings", "template_edges", "template_valid",
                     "reference_centers", "offsets", "point_ids", "active", "lost",
                     "self_maps")
CARRY_PER_FRAME_KEYS = ("search_centers", "template_epochs", "update_mask",
                        "start_warps", "has_start", "research_below")


def integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative Python integer")
    return value


def warp_width_for(subpixel_method, shape="affine"):
    """Width of start_warps: twelve for a quadratic IC-GN session, otherwise six."""
    return (QUADRATIC_WARP_WIDTH if subpixel_method == "icgn" and shape == "quadratic"
            else AFFINE_WARP_WIDTH)


def row_width_for(warp_width):
    """Width of a stateful row: 14, or 20 with the quadratic second derivatives."""
    _check_warp_width(warp_width)
    return QUADRATIC_ROW_WIDTH if warp_width == QUADRATIC_WARP_WIDTH else ROW_WIDTH


def _check_warp_width(warp_width):
    if type(warp_width) is not int or warp_width not in WARP_WIDTHS:
        raise ValueError(f"warp width must be one of {WARP_WIDTHS}")
    return warp_width


def validate_metadata(value, kind):
    base = {"schema_version", "session_id", "signature", "frame_index"}
    extra = ({"state_epoch", "mode", "global_motion_comp", "icgn_fallback"} if kind == "init"
             else {"from_epoch", "to_epoch"} if kind == "update" else {"state_epoch"})
    if kind not in ("init", "match", "update") or not isinstance(value, Mapping) or set(value) != base | extra:
        raise ValueError("invalid stateful metadata keys")
    out = dict(value)
    if integer(out["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported stateful schema")
    if not isinstance(out["session_id"], str) or not 1 <= len(out["session_id"]) <= 128:
        raise ValueError("invalid session_id")
    if not isinstance(out["signature"], str) or not re.fullmatch("[0-9a-f]{64}", out["signature"]):
        raise ValueError("signature must be SHA-256")
    for key in ("frame_index", "state_epoch", "from_epoch", "to_epoch"):
        if key in out:
            integer(out[key], key)
    if kind == "init":
        if out["mode"] not in MODES:
            raise ValueError("invalid reference mode")
        if type(out["global_motion_comp"]) is not bool or out["icgn_fallback"] not in ("nan", "parabola"):
            raise ValueError("invalid stateful options")
        if out["state_epoch"] != 0 or out["frame_index"] != 0:
            raise ValueError("initial frame and epoch must be zero")
    if kind == "update" and out["to_epoch"] != out["from_epoch"] + 1:
        raise ValueError("state epoch must advance exactly once")
    return out


def array_specs(n, ss, warp_width=AFFINE_WARP_WIDTH):
    """Exact dtype and shape of each state array (``warp_width``: 6 or 12)."""
    _check_warp_width(warp_width)
    return {"templates": (np.dtype("float32"), (n, ss, ss)),
            "template_rings": (np.dtype("float32"), (n, 4, ss)),
            "template_edges": (np.dtype("uint8"), (n,)),
            **{key: (np.dtype("float64"), (n, 2)) for key in
               ("reference_centers", "search_centers", "offsets")},
            **{key: (np.dtype("int64"), (n,)) for key in ("point_ids", "template_epochs")},
            **{key: (np.dtype("uint8"), (n,)) for key in
               ("active", "lost", "update_mask", "template_valid", "has_start")},
            "self_maps": (np.dtype("float64"), (n, 2, 3, 3)),
            "start_warps": (np.dtype("float64"), (n, warp_width)),
            "research_below": (np.dtype("float64"), (n,))}


def validate_state_arrays(arrays, n, ss, warp_width=AFFINE_WARP_WIDTH):
    if not isinstance(arrays, Mapping) or set(arrays) != set(ARRAY_KEYS):
        raise ValueError("state arrays must have exactly the declared keys")
    for key, (dtype, shape) in array_specs(n, ss, warp_width).items():
        a = arrays[key]
        if not isinstance(a, np.ndarray) or a.dtype != dtype or a.shape != shape:
            raise ValueError(f"{key}: exact dtype {dtype} and shape {shape} required")
    if not np.array_equal(arrays["point_ids"], np.arange(n, dtype=np.int64)):
        raise ValueError("point IDs must be exactly 0..N-1 in stable order")
    if np.any(arrays["template_epochs"] < 0):
        raise ValueError("negative template epoch")
    for key in ("active", "lost", "update_mask", "template_valid", "has_start"):
        if np.any(arrays[key] > 1):
            raise ValueError(f"{key} must contain only 0 or 1")
    if np.any(arrays["template_edges"] > 15):
        raise ValueError("template_edges must contain only the four side bits")
    starts = arrays["has_start"].astype(bool)
    if np.isinf(arrays["start_warps"]).any() or not np.isfinite(arrays["start_warps"][starts]).all():
        raise ValueError("start warps must be finite where a start is given")
    if np.isinf(arrays["research_below"]).any():
        raise ValueError("research thresholds may be NaN, never infinity")
    if np.any(arrays["active"] & arrays["lost"]):
        raise ValueError("active and lost overlap")
    valid = arrays["active"].astype(bool) & arrays["template_valid"].astype(bool)
    for key in ("reference_centers", "search_centers", "offsets"):
        if not np.isfinite(arrays[key][valid]).all():
            raise ValueError(f"{key} must be finite for active valid points")
    if np.isinf(arrays["self_maps"]).any():
        raise ValueError("self maps may contain NaN for unavailable domains, never infinity")
    return dict(arrays)


def freeze_arrays(arrays):
    """Snapshot shared buffers once; bytes backing prevents later host mutation."""
    return {k: np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)
            for k, a in arrays.items()}


def state_digest(metadata, arrays):
    h = hashlib.sha256(json.dumps(dict(metadata), sort_keys=True, separators=(",", ":"),
                                  allow_nan=False).encode("utf-8"))
    for key in ARRAY_KEYS:
        a = arrays[key]
        h.update(json.dumps((key, a.dtype.str, a.shape), separators=(",", ":")).encode("ascii"))
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def state_ack(metadata, arrays):
    return {**metadata, "payload_sha256": state_digest(metadata, arrays)}


def is_frozen(array):
    """Whether ``array`` is read-only and backed by bytes (freeze_arrays)."""
    if not isinstance(array, np.ndarray) or array.flags.writeable:
        return False
    base = array
    while isinstance(base, np.ndarray):
        base = base.base
    return isinstance(base, bytes)


def _hash_array(h, key, array):
    h.update(json.dumps((key, array.dtype.str, array.shape), separators=(",", ":")).encode("ascii"))
    h.update(memoryview(np.ascontiguousarray(array)).cast("B"))


def carry_static_digest(arrays):
    """SHA-256 of the reference part of a carry-over state (CARRY_STATIC_KEYS)."""
    h = hashlib.sha256(b"shinari-carryover-static\0")
    for key in CARRY_STATIC_KEYS:
        _hash_array(h, key, arrays[key])
    return h.hexdigest()


def carry_frame_specs(n, warp_width=AFFINE_WARP_WIDTH):
    """Exact dtype and shape of each CARRY_PER_FRAME_KEYS array for n points."""
    return {key: spec for key, spec in array_specs(n, 1, warp_width).items()
            if key in CARRY_PER_FRAME_KEYS}


def carry_frame_arrays(arrays, n, *, copy=True, warp_width=AFFINE_WARP_WIDTH):
    """The per-frame arrays of a carry-over state, checked for exact dtype and shape.

    ``copy`` returns frozen copies (freeze_arrays); otherwise the caller's arrays.
    """
    if not isinstance(arrays, Mapping):
        raise ValueError("state arrays must have exactly the declared keys")
    out = {}
    for key, (dtype, shape) in carry_frame_specs(n, warp_width).items():
        a = arrays.get(key)
        if not isinstance(a, np.ndarray) or a.dtype != dtype or a.shape != shape:
            raise ValueError(f"{key}: exact dtype {dtype} and shape {shape} required")
        out[key] = a
    return freeze_arrays(out) if copy else out


def validate_carry_frame(per, static):
    """validate_state_arrays for the per-frame arrays against the reference part."""
    if np.any(per["template_epochs"] < 0):
        raise ValueError("negative template epoch")
    for key in ("update_mask", "has_start"):
        if np.any(per[key] > 1):
            raise ValueError(f"{key} must contain only 0 or 1")
    starts = per["has_start"].astype(bool)
    if np.isinf(per["start_warps"]).any() or not np.isfinite(per["start_warps"][starts]).all():
        raise ValueError("start warps must be finite where a start is given")
    if np.isinf(per["research_below"]).any():
        raise ValueError("research thresholds may be NaN, never infinity")
    valid = static["active"].astype(bool) & static["template_valid"].astype(bool)
    if not np.isfinite(per["search_centers"][valid]).all():
        raise ValueError("search_centers must be finite for active valid points")
    return per


def carry_frame_digest(metadata, per, static_digest):
    """SHA-256 of a carry-over call: its metadata, the static digest and the per-frame arrays."""
    if not isinstance(static_digest, str) or not re.fullmatch("[0-9a-f]{64}", static_digest):
        raise ValueError("carry-over static digest must be SHA-256")
    h = hashlib.sha256(json.dumps(dict(metadata), sort_keys=True, separators=(",", ":"),
                                  allow_nan=False).encode("utf-8"))
    h.update(b"\0carryover-static\0" + static_digest.encode("ascii"))
    for key in CARRY_PER_FRAME_KEYS:
        _hash_array(h, key, per[key])
    return h.hexdigest()


def carry_frame_ack(metadata, per, static_digest):
    return {**metadata, "payload_sha256": carry_frame_digest(metadata, per, static_digest)}


def verify_ack(ack, metadata, arrays):
    if not isinstance(ack, Mapping) or set(ack) != set(metadata) | {"payload_sha256"}:
        raise ValueError("stateful ACK keys mismatch")
    for key in ("schema_version", "frame_index", "state_epoch", "from_epoch", "to_epoch"):
        if key in ack:
            integer(ack[key], key)
    if dict(ack) != state_ack(metadata, arrays):
        raise ValueError("stateful ACK does not match submitted state")


def chain_record_spec(n):
    """Exact dtype and shape of the chain record of ``n`` points."""
    return CHAIN_DTYPE, (n, CHAIN_WIDTH)


def _integers(value, name):
    if (not isinstance(value, (tuple, list)) or not value
            or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
                   for v in value)):
        raise ValueError(f"{name} must be a nonempty sequence of integers")
    return tuple(int(v) for v in value)


def _subset_sequence(value):
    sizes = _integers(value, "subset_sequence")
    if len(sizes) < 2 or any(v < 1 or v % 2 != 1 for v in sizes) or any(
            b >= a for a, b in zip(sizes, sizes[1:])):
        raise ValueError("subset_sequence must descend through odd sizes to the target")
    return sizes


def chain_stop_status(subset_sequence, selected_subset, reason):
    """The product's ProgressivePointMatch.status of a chain stopped short of its target.

    ``"subset_<size>:<name>"``: the stage that stopped is the first size when
    no subset was selected (``selected_subset`` 0), otherwise the size after
    ``selected_subset``; ``reason`` is a stop_reason code 1-6.
    """
    sizes = _subset_sequence(subset_sequence)
    for value, name in ((reason, "reason"), (selected_subset, "selected_subset")):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    if int(reason) not in CHAIN_REASON_NAMES:
        raise ValueError("reason must be a stop_reason code 1-6")
    selected = int(selected_subset)
    if selected == 0:
        size = sizes[0]
    elif selected in sizes[:-1]:
        size = sizes[sizes.index(selected) + 1]
    else:
        raise ValueError("selected_subset must be 0 or a size before the target")
    return f"subset_{size}:{CHAIN_REASON_NAMES[int(reason)]}"


def validate_chain_record(chain, n, subset_sequence, refine_radii, *, icgn):
    """Check a returned chain record of ``n`` points; return it unchanged.

    ``chain`` must be int32 (n, CHAIN_WIDTH) and hold no CHAIN_UNSET. The
    rules are those of the product's chain (progressive_dic.
    match_progressive_point, dic_engine._match_progressive_carryover_point):
    a point without a chain has an all-zero row; the selected subset is 0 or
    a size of ``subset_sequence``; a chain reached the target exactly when it
    selected the last size, and a chain that stopped short names the reason
    (1-6) while one that reached the target names none. A chain that failed
    its first stage has no boundary expansion; any other chain has at most
    ``len(refine_radii) - 1`` per later stage it attempted. Flags are IC-GN
    only (``icgn``): IC-GN is attempted exactly when a subset was selected,
    and accepted, retained and retryable exclude each other.
    """
    sizes = _subset_sequence(subset_sequence)
    radii = _integers(refine_radii, "refine_radii")
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    if not isinstance(chain, np.ndarray) or chain.dtype != CHAIN_DTYPE or chain.shape != (n, CHAIN_WIDTH):
        raise ValueError(f"chain record: exact dtype int32 and shape {(int(n), CHAIN_WIDTH)} required")
    if np.any(chain < 0):
        raise ValueError("chain record holds unset or negative values")
    ran, selected, reached, reason, expansions, flags = (
        chain[:, k].astype(np.int64) for k in range(CHAIN_WIDTH))
    if np.any(ran > 1) or np.any(reached > 1):
        raise ValueError("chain_ran and target_reached must be 0 or 1")
    idle = ran == 0
    if np.any(chain[idle] != 0):
        raise ValueError("a point without a chain must have an all-zero chain row")
    position = np.full(len(chain), -1, dtype=np.int64)
    for index, size in enumerate(sizes):
        position[selected == size] = index
    if np.any((selected != 0) & (position < 0)):
        raise ValueError("selected_subset must be 0 or a size of subset_sequence")
    if not np.array_equal(reached == 1, selected == sizes[-1]):
        raise ValueError("target_reached must mark exactly the chains that selected the target")
    stopped = ~idle & (reached == 0)
    if (np.any(reason > CHAIN_REASON_PEAK_CAPTURE) or np.any(stopped & (reason == 0))
            or np.any(~stopped & (reason != 0))):
        raise ValueError("stop_reason must name the stage of exactly the chains that stopped short")
    # Later stages attempted: up to the one after the selected subset.
    later = np.minimum(position + 1, len(sizes) - 1)
    if np.any(expansions > later * (len(radii) - 1)):
        raise ValueError("boundary_expansions exceeds the radii of the attempted stages")
    if np.any(flags > CHAIN_FLAG_MASK):
        raise ValueError("unknown chain flags")
    if not icgn:
        if np.any(flags):
            raise ValueError("chain flags belong to IC-GN only")
        return chain
    attempted = (flags & CHAIN_ICGN_ATTEMPTED) != 0
    outcomes = (((flags & CHAIN_ICGN_ACCEPTED) != 0).astype(np.int64)
                + ((flags & CHAIN_RETAINED) != 0) + ((flags & CHAIN_RETRYABLE) != 0))
    if not np.array_equal(attempted, selected > 0):
        raise ValueError("IC-GN must be attempted exactly for the chains that selected a subset")
    if np.any(outcomes > 1) or np.any(~attempted & (outcomes > 0)):
        raise ValueError("accepted, retained and retryable exclude each other and need an attempt")
    return chain


def validate_chain_rows(rows, chain, *, icgn, icgn_fallback):
    """Check the kinds of progressive carry-over rows against their chain record.

    ``chain`` is a record of the same points that validate_chain_record
    accepted. As in the product's _match_progressive_carryover_point, a chain
    that selected a subset gives kind 5 (IC-GN accepted, or the Parabola or
    Gaussian chain), kind 6 (IC-GN rejected with icgn_fallback="parabola")
    or, with icgn_fallback="nan", a missing row. A chain that failed its first
    stage leaves the carry-over procedure's row (IC-GN kinds 0, 1, 2 and 4,
    kind 4 only with icgn_fallback="parabola"; Parabola/Gaussian 0 and 3).
    Without a chain an IC-GN row is missing (its target template leaves the
    image) and a Parabola/Gaussian row comes from the search around its start
    (3) or is missing. Returns ``rows``.
    """
    rows = np.asarray(rows)
    if (not isinstance(chain, np.ndarray) or chain.ndim != 2 or chain.shape[1] != CHAIN_WIDTH
            or rows.ndim != 2 or rows.shape[0] != chain.shape[0]
            or rows.shape[1] not in (ROW_WIDTH, QUADRATIC_ROW_WIDTH)):
        raise ValueError("rows and chain record must describe the same points")
    if icgn_fallback not in ("nan", "parabola"):
        raise ValueError("icgn_fallback must be 'nan' or 'parabola'")
    found, kind_values = rows[:, 1], rows[:, 5]
    if not np.all(np.isin(found, (0.0, 1.0))):
        raise ValueError("found must be 0 or 1")
    if not np.all(np.isin(kind_values, PROGRESSIVE_CARRY_KINDS)):
        raise ValueError("unknown carry-over kind")
    kinds = kind_values.astype(np.int64)
    solved = found == 1
    if np.any(solved == (kinds == CARRY_FAILED)):
        raise ValueError("a solved row needs a kind 1-6 and a missing row kind 0")
    ran = chain[:, 0] == 1
    selected = chain[:, 1] > 0
    flags = chain[:, 5]
    if not icgn:
        if np.any(selected & (kinds != CARRY_FROM_PROGRESSIVE)):
            raise ValueError("a Parabola/Gaussian chain that selected a subset gives kind 5")
        if np.any(~selected & ~np.isin(kinds, (CARRY_FAILED, CARRY_PEAK_FIT))):
            raise ValueError("a Parabola/Gaussian point without a selected subset gives kind 0 or 3")
        return rows
    accepted = (flags & CHAIN_ICGN_ACCEPTED) != 0
    retained = (flags & CHAIN_RETAINED) != 0
    if np.any(~ran & solved):
        raise ValueError("an IC-GN point without a chain has no solution")
    first_failed = ran & ~selected
    if np.any(first_failed & ~np.isin(kinds, (CARRY_FAILED, CARRY_FROM_START, CARRY_FROM_SEARCH,
                                              CARRY_FALLBACK_FIT))):
        raise ValueError("a chain that failed its first stage keeps the carry-over row")
    expected = np.where(accepted, CARRY_FROM_PROGRESSIVE,
                        np.where(retained, CARRY_PROGRESSIVE_FALLBACK_FIT, CARRY_FAILED))
    if np.any(selected & (kinds != expected)):
        raise ValueError("the kind of a chain row must follow its IC-GN outcome")
    if icgn_fallback == "nan" and np.any(retained):
        raise ValueError("icgn_fallback='nan' never keeps the chain's value")
    if icgn_fallback == "nan" and np.any(kinds == CARRY_FALLBACK_FIT):
        raise ValueError("icgn_fallback='nan' leaves no peak fit")
    if icgn_fallback == "parabola" and np.any(selected & ~accepted & ~retained):
        raise ValueError("icgn_fallback='parabola' keeps the chain's value of a rejected IC-GN")
    return rows
