"""GPU point matching with CPU-owned fixed, sequential, adaptive and carry-over state.

Tracking thresholds, loss counters and reference replacement decisions remain
in the product engine. This session only executes a submitted frame and commits
an explicitly acknowledged reference delta. A failed session is never reused.
Carry-over matches a fixed reference from each point's submitted start; the
engine prepares the starts and reviews the matches. Its reference part is kept
from init; each carry-over match and update reads and acknowledges only the
per-frame arrays (stateful_protocol.CARRY_PER_FRAME_KEYS).
A quadratic IC-GN session (``icgn_settings.shape``) refines twelve-value
warps: its starts have twelve values, its rows 20 columns (the six second
derivatives last), and an accepted warp also bends the material point's
offset, as the product's IC-GN paths do.
"""
from __future__ import annotations

from dataclasses import replace
import math
import threading
import uuid

import numpy as np

from .contracts import CompactZNCCResult, ZNCCGeometry
from .icgn_reference import (accepted_mask, CANDIDATE_BOUND_SLACK, search_boundary_mask,
    recompute_candidates_in_chunks, STATUS_SEARCH_BOUNDARY, STATUS_REFERENCE_OUT_OF_BOUNDS,
    STATUS_ACCEPTED_CONVERGED, STATUS_SEED_INVALID, PEAK_MOVE_LIMIT, mark_moved_from_start)
from .stateful_protocol import (validate_metadata, validate_state_arrays,
    freeze_arrays, state_ack, CARRY_FRAME_KEYS, CARRY_FAILED,
    CARRY_FROM_START, CARRY_FROM_SEARCH, CARRY_PEAK_FIT, CARRY_FALLBACK_FIT,
    QUADRATIC_WARP_WIDTH, carry_frame_ack, carry_frame_arrays, carry_static_digest,
    row_width_for, validate_carry_frame, warp_width_for)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _fit_cross(cross, method, observable=(True, True)):
    """Product three-point arithmetic, including its shared Gaussian gate."""
    c, xm, xp, ym, yp = map(float, cross)
    samples = [c]
    if observable[0]:
        samples.extend((xm, xp))
    if observable[1]:
        samples.extend((ym, yp))
    gaussian = method == "gaussian" and min(samples) > 1e-6
    out = []
    for a, b, enabled in ((xm, xp, observable[0]), (ym, yp, observable[1])):
        if not enabled:
            out.append(0.0)
            continue
        center = c
        if gaussian:
            a, center, b = math.log(a), math.log(center), math.log(b)
        den = a - 2 * center + b
        d = 0.5 * (a - b) / den if abs(den) > 1e-10 else 0.0
        out.append(0.0 if d < -1.0 or d > 1.0 else d)
    return tuple(out)


def _map_cross(a):
    return (a[1, 1], a[1, 0], a[1, 2], a[0, 1], a[2, 1])


def _corrected_fit(current_map, self_map, method):
    cross, own = _map_cross(current_map), _map_cross(self_map)
    if method == "gaussian" and min(min(cross), min(own)) <= 1e-6:
        method = "parabola"
    dx, dy = _fit_cross(cross, method)
    ox, oy = _fit_cross(own, method)
    return dx - ox, dy - oy


def _axis_fit(values, method):
    if len(values) != 3 or not np.isfinite(values).all():
        return 0.0
    a, b, c = map(float, values)
    if method == "gaussian" and min(a, b, c) > 1e-6:
        a, b, c = math.log(a), math.log(b), math.log(c)
    den = a - 2 * b + c
    if den >= -1e-10:
        return 0.0
    d = 0.5 * (a - c) / den
    return 0.0 if d < -1.0 or d > 1.0 else d


def _quadratic_offset(p, ox, oy):
    """The second-order part of a material offset (ox, oy) under the quadratic warp p.

    ``p`` is the twelve-value warp (affine six, then d2u/dx2, d2u/dxdy,
    d2u/dy2, d2v/dx2, d2v/dxdy, d2v/dy2). Same operations and order as the
    product's ``0.5 * uxx * ox * ox + uxy * ox * oy + 0.5 * uyy * oy * oy``.
    """
    return (0.5 * p[6] * ox * ox + p[7] * ox * oy + 0.5 * p[8] * oy * oy,
            0.5 * p[9] * ox * ox + p[10] * ox * oy + 0.5 * p[11] * oy * oy)


def _boundary(px, py, bounds, search, half, sr, shape):
    """Nominal response cell: configured edges reject, clipped image edges do not."""
    lo_x, hi_x, lo_y, hi_y = map(int, bounds)
    sx, sy = map(int, search)
    h, w = shape
    return (hi_x - lo_x <= 1 or hi_y - lo_y <= 1
            or not (lo_x <= px < hi_x and lo_y <= py < hi_y)
            or (px == lo_x and sx - half - sr >= 0)
            or (px == hi_x - 1 and sx + half + sr + 1 <= w)
            or (py == lo_y and sy - half - sr >= 0)
            or (py == hi_y - 1 and sy + half + sr + 1 <= h))


class StatefulZNCCSession:
    def __init__(self, reference, centers, *, subset_size, search_range,
                 metadata, arrays, subpixel_method, icgn_settings,
                 fused_options, image_edge_policy="one_sided", capability=None,
                 icgn_grid_shape=None):
        from .fused_backend import CupyFusedZNCCMatcher
        from .icgn_backend import FixedReferenceICGNSession
        from .stateful_store import CupySlotStore
        self.metadata = validate_metadata(metadata, "init")
        self.n, self.ss = len(centers), subset_size
        if subpixel_method not in ("parabola", "gaussian", "icgn"):
            raise ValueError("unsupported subpixel method")
        self.method, self.settings = subpixel_method, icgn_settings
        self.state = freeze_arrays(validate_state_arrays(arrays, self.n, self.ss,
                                                         self._warp_width()))
        if np.any(self.state["template_epochs"]) or np.any(self.state["update_mask"]):
            raise ValueError("initial template epochs and update mask must be zero")
        if self.metadata["mode"] == "sequential" and subpixel_method != "icgn":
            raise ValueError("sequential reference requires IC-GN")
        if subpixel_method == "icgn" and (icgn_settings.seed_retry or icgn_settings.candidate_switch):
            raise ValueError("stateful matching has no neighbour retry or candidate switch")
        self.grid_shape = icgn_grid_shape
        if image_edge_policy != "one_sided" or fused_options.verify_ambiguous_with_opencv:
            raise ValueError("stateful matching requires pure GPU one-sided edge handling")
        # A searched carry-over bspline5 peak also refines its competing peaks,
        # as the product does; the matcher reports the best response outside it.
        self.carry_candidates = bool(self.metadata["mode"] == "carryover"
                                     and subpixel_method == "icgn"
                                     and icgn_settings.interpolation == "bspline5")
        if self.carry_candidates:
            fused_options = replace(fused_options, track_outside_max=True)
        self.geometry = ZNCCGeometry(subset_size, search_range)
        self.image_shape = tuple(reference.shape)
        self.mode = self.metadata["mode"]
        # Carry-over keeps this reference part for the whole session.
        self._static_digest = (carry_static_digest(self.state)
                               if self.mode == "carryover" else None)
        self.device_index = fused_options.device_index
        self.epoch = self.frame_index = self.processed_frames = 0
        self.phase = "initializing"
        self.failed = self.closed = False
        self._lock = threading.RLock()
        self.matcher = self.refiner = self.store = None
        self.slots = 2 * np.arange(self.n, dtype=np.int64)
        self.attempt_id = uuid.uuid4().hex
        self.last_kernel_ms = 0.0
        self.last_algorithm = ""
        self.last_accepted = 0
        self.last_status = {}
        self.last_retry_rounds = self.last_rescued = 0
        self.last_candidate_triggered = self.last_candidate_switched = 0
        self._nonfinite_operations = []
        self.capability = capability
        try:
            # Initial full-image reference values are not used for stateful
            # matching: all reference rows are replaced by the CPU snapshot.
            initializer = np.zeros(self.image_shape, dtype=np.float32)
            anchors = np.tile([subset_size // 2, subset_size // 2], (self.n, 1)).astype(np.float64)
            self.matcher = CupyFusedZNCCMatcher(initializer, anchors, self.geometry, options=fused_options)
            # The store's invariants have the refiner's shape function.
            self.store = CupySlotStore(self.n, subset_size, device_id=self.device_index,
                                       prepare_icgn=self.method == "icgn",
                                       shape=self._shape())
            self.store.stage(self.slots, self.state["templates"], self.state["template_rings"], self.state["template_edges"])
            self.store.fence()
            if self.method == "icgn":
                self.refiner = FixedReferenceICGNSession(initializer, anchors[:, 0].astype(np.int64),
                    anchors[:, 1].astype(np.int64), subset_size, icgn_settings, device_index=self.device_index)
            self.phase = "ready"
        except BaseException:
            self.failed = True
            self.close()
            raise

    def _shape(self):
        """The IC-GN shape function of this session ("affine" without IC-GN)."""
        settings = getattr(self, "settings", None)
        if self.method != "icgn" or settings is None:
            return "affine"
        return settings.shape

    def _warp_width(self):
        """Width of a start warp and of a refined warp: 12 quadratic, otherwise 6."""
        return warp_width_for(self.method, self._shape())

    def _header(self, metadata, kind):
        value = validate_metadata(metadata, kind)
        if self.failed or self.closed:
            raise RuntimeError("stateful session is unusable")
        if value["session_id"] != self.metadata["session_id"] or value["signature"] != self.metadata["signature"]:
            raise ValueError("session/signature mismatch")
        if value["frame_index"] != self.frame_index:
            raise ValueError("out-of-order frame")
        if value["from_epoch" if kind == "update" else "state_epoch"] != self.epoch:
            raise ValueError("stale state epoch")
        return value

    def _bind(self, active):
        ids = np.flatnonzero(active).astype(np.int64)
        data = self.store.zncc_rows(self.slots[ids])
        self.matcher.valid, self.matcher.valid_indices, self.matcher.n_valid = active, ids, len(ids)
        for key in ("templates", "template_norm", "template_sum", "template_inv_norm"):
            setattr(self.matcher, key, data[key])
        if self.refiner is not None:
            fields = self.store.icgn_fields()
            for key in ("d_zero_mean", "d_gx", "d_gy", "d_norm", "d_hinv", "d_status"):
                setattr(self.refiner, key, fields[key])
            self.refiner.n = 2 * self.n
            sentinel = np.full(2 * self.n, -1, dtype=np.int64)
            self.refiner.precomp = replace(self.refiner.precomp, f_norm=fields["host_norm"],
                status=fields["host_status"], center_x=sentinel, center_y=sentinel.copy())

    def _carry_static_digest(self):
        """Digest of the reference part received at init (carry-over only)."""
        value = getattr(self, "_static_digest", None)
        if value is None:
            value = self._static_digest = carry_static_digest(self.state)
        return value

    def match(self, current, metadata, arrays):
        with self._lock:
            try:
                meta = self._header(metadata, "match")
                if self.phase != "ready":
                    raise ValueError("frame must be committed before matching again")
                if self.mode == "carryover":
                    # The reference part is the one received at init; only the
                    # per-frame arrays are read, copied and acknowledged.
                    per = validate_carry_frame(carry_frame_arrays(
                        arrays, self.n, warp_width=self._warp_width()), self.state)
                    if not _same(per["template_epochs"], self.state["template_epochs"]):
                        raise ValueError("match changed committed template_epochs")
                    incoming = {**self.state, **per}
                    acknowledge = lambda: carry_frame_ack(meta, per, self._carry_static_digest())
                else:
                    incoming = freeze_arrays(validate_state_arrays(arrays, self.n, self.ss,
                                                                   self._warp_width()))
                    for key in incoming:
                        if (key not in ("search_centers", "update_mask")
                                and not _same(incoming[key], self.state[key])):
                            raise ValueError(f"match changed committed {key}")
                    acknowledge = lambda: state_ack(meta, incoming)
                if np.any(incoming["update_mask"]):
                    raise ValueError("match update mask must be zero")
                self.phase = "matching"
                self._nonfinite_operations = []
                image = np.array(current, dtype=np.float32, copy=True, order="C")
                if image.shape != self.image_shape:
                    raise ValueError("current shape mismatch")
                active = (incoming["active"] & incoming["template_valid"] & (1-incoming["lost"])).astype(bool)
                rounded = np.zeros((self.n, 2), dtype=np.int64)
                rounded[active] = np.rint(incoming["search_centers"][active]).astype(np.int64)
                self._bind(active)
                seeds = rounded - np.column_stack((self.matcher.cx, self.matcher.cy))
                if self.mode == "carryover":
                    rows, search_ms = self._carryover_rows(image, incoming, rounded, seeds, active)
                else:
                    compact = self._search(image, seeds, active)
                    search_ms = float(compact.kernel_ms)
                    rows = self._rows(image, incoming, rounded, seeds, active, compact)
                self.store.fence()
                self.last_kernel_ms = search_ms + float(getattr(self.refiner, "last_kernel_ms", 0))
                self.last_accepted = int(np.count_nonzero(accepted_mask(rows[:, 12]) & np.isfinite(rows[:, 2])))
                self.processed_frames += 1
                self.phase = "awaiting_update"
                return rows, acknowledge()
            except BaseException:
                self.failed = True
                raise

    def _carryover_update(self, meta, arrays):
        """Commit a carry-over frame: the per-frame arrays only, no template change."""
        per = validate_carry_frame(carry_frame_arrays(
            arrays, self.n, warp_width=self._warp_width()), self.state)
        mask = per["update_mask"].astype(bool)
        old = self.state
        if np.any(mask & (old["template_epochs"] == np.iinfo(np.int64).max)):
            raise ValueError("template epoch overflow")
        if not np.array_equal(per["template_epochs"], old["template_epochs"] + mask.astype(np.int64)):
            raise ValueError("template generation does not match update mask")
        if mask.any():
            raise ValueError("fixed references cannot change templates")
        ack = carry_frame_ack(meta, per, self._carry_static_digest())
        self.state = {**old, **per}
        self.epoch, self.frame_index = meta["to_epoch"], self.frame_index + 1
        self.phase = "ready"
        return ack

    def update(self, metadata, arrays):
        with self._lock:
            try:
                meta = self._header(metadata, "update")
                if self.phase != "awaiting_update":
                    raise ValueError("update requires one completed frame")
                if self.mode == "carryover":
                    return self._carryover_update(meta, arrays)
                state = freeze_arrays(validate_state_arrays(arrays, self.n, self.ss,
                                                            self._warp_width()))
                mask = state["update_mask"].astype(bool)
                old = self.state
                if np.any(old["lost"] & (1-state["lost"])):
                    raise ValueError("lost point resurrection")
                if np.any(mask & (old["template_epochs"] == np.iinfo(np.int64).max)):
                    raise ValueError("template epoch overflow")
                if not np.array_equal(state["template_epochs"], old["template_epochs"] + mask.astype(np.int64)):
                    raise ValueError("template generation does not match update mask")
                if self.mode in ("fixed", "carryover") and mask.any():
                    raise ValueError("fixed references cannot change templates")
                if self.mode == "sequential" and not mask.all():
                    raise ValueError("sequential reference must replace every row")
                if self.mode == "adaptive" and np.any(mask & (~state["active"].astype(bool) | ~state["template_valid"].astype(bool))):
                    raise ValueError("adaptive update requires an active complete template")
                for key in ("templates", "template_rings", "template_edges", "offsets", "self_maps", "template_valid"):
                    if not _same(state[key][~mask], old[key][~mask]):
                        raise ValueError(f"unmasked {key} changed")
                if self.mode in ("fixed", "carryover") and not _same(state["reference_centers"], old["reference_centers"]):
                    raise ValueError("fixed reference centers changed")
                if self.mode != "carryover":
                    for key in CARRY_FRAME_KEYS:
                        if not _same(state[key], old[key]):
                            raise ValueError(f"{key} belongs to carry-over only")
                ids = np.flatnonzero(mask).astype(np.int64)
                slots = self.slots.copy()
                slots[ids] ^= 1
                ack = state_ack(meta, state)
                if len(ids):
                    self.store.stage(slots[ids], state["templates"][ids], state["template_rings"][ids],
                                     state["template_edges"][ids])
                    self.store.fence()
                # Publish host and device generations only after the fence.
                self.state, self.slots = state, slots
                self.epoch, self.frame_index = meta["to_epoch"], self.frame_index + 1
                self.phase = "ready"
                return ack
            except BaseException:
                self.failed = True
                raise

    def _peak_offsets(self, image, state, rounded, compact, ids, method, corrected):
        from .patch_correlation import correlate_patch_pairs
        half, sr = self.geometry.half, self.geometry.search_range
        h, w = self.image_shape
        offsets = {}
        jobs = {}
        def job(i, tag, patch, template, own=None):
            key = (patch.shape, template.shape)
            jobs.setdefault(key, []).append((i, tag, patch, template, own))
        for i in ids:
            px, py = int(compact.peak_x[i]), int(compact.peak_y[i])
            sx, sy = map(int, rounded[i])
            x0, y0 = sx-half-sr+px, sy-half-sr+py
            lo_x, hi_x, lo_y, hi_y = map(int, compact.response_bounds[i])
            tmpl = state["templates"][i]
            if corrected:
                own = state["self_maps"][i]
                full = np.isfinite(own[0]).all() and x0 >= 1 and y0 >= 1 and x0+self.ss < w and y0+self.ss < h
                if full:
                    job(i, "corrected", image[y0-1:y0+self.ss+1, x0-1:x0+self.ss+1], tmpl, own[0])
                else:
                    job(i, "corrected", image[y0:y0+self.ss, x0:x0+self.ss], tmpl[1:-1, 1:-1], own[1])
                continue
            offsets[i] = list(_fit_cross(compact.cross[i], method,
                (lo_x < px < hi_x-1, lo_y < py < hi_y-1)))
            # These exact strips reproduce the product one-sided axis fit.
            if px == lo_x and sx-half-sr < 0 and hi_x-lo_x >= 2 and x0 == 0 and y0 >= 0 and y0+self.ss <= h and x0+self.ss+1 <= w:
                job(i, 0, image[y0:y0+self.ss, x0:x0+self.ss+1], tmpl[:, 1:])
            elif px == hi_x-1 and sx+half+sr+1 > w and hi_x-lo_x >= 2 and x0+self.ss == w and x0 >= 1 and y0 >= 0 and y0+self.ss <= h:
                job(i, 0, image[y0:y0+self.ss, x0-1:x0+self.ss], tmpl[:, :-1])
            if py == lo_y and sy-half-sr < 0 and hi_y-lo_y >= 2 and y0 == 0 and x0 >= 0 and x0+self.ss <= w and y0+self.ss+1 <= h:
                job(i, 1, image[y0:y0+self.ss+1, x0:x0+self.ss], tmpl[1:, :])
            elif py == hi_y-1 and sy+half+sr+1 > h and hi_y-lo_y >= 2 and y0+self.ss == h and y0 >= 1 and x0 >= 0 and x0+self.ss <= w:
                job(i, 1, image[y0-1:y0+self.ss, x0:x0+self.ss], tmpl[:-1, :])
        for group in jobs.values():
            maps = correlate_patch_pairs(np.stack([j[2] for j in group]), np.stack([j[3] for j in group]),
                                          device_index=self.device_index)
            for (i, tag, _, _, own), result in zip(group, maps):
                if tag == "corrected":
                    offsets[i] = list(_corrected_fit(result, own, method))
                else:
                    offsets[i][tag] = _axis_fit(result.ravel(), method)
        return offsets

    def _rows(self, image, state, rounded, seeds, active, compact):
        half, sr = self.geometry.half, self.geometry.search_range
        width = self._warp_width()
        quadratic = width == QUADRATIC_WARP_WIDTH
        rows = np.full((self.n, row_width_for(width)), np.nan, dtype=np.float64)
        rows[:, 0], rows[:, 1] = np.arange(self.n), 0
        rows[:, 12], rows[:, 13] = STATUS_REFERENCE_OUT_OF_BOUNDS, 0
        ids = np.flatnonzero(compact.valid & active)
        boundary = np.ones(self.n, dtype=bool)
        peak = rounded - sr + np.column_stack((compact.peak_x, compact.peak_y))
        for i in ids:
            boundary[i] = _boundary(compact.peak_x[i], compact.peak_y[i], compact.response_bounds[i], rounded[i], half, sr, self.image_shape)
            if boundary[i]:
                rows[i, 12] = STATUS_SEARCH_BOUNDARY
                if self.mode != "adaptive":
                    rows[i, 1] = 1
        fit_ids = ids[~boundary[ids]]
        selected = {}
        if self.method == "icgn" and len(ids):
            prepared = self.refiner.prepare_frame(image)
            candidate_ids, origins, limits = [], [], []
            for i in ids:
                if self.mode == "adaptive":
                    # The tracked position is a prediction; the window check
                    # below is its limit. The integer peak is matched here.
                    first = state["search_centers"][i] - state["offsets"][i]
                    candidate_ids.append(i); origins.append(first); limits.append(np.inf)
                    if not boundary[i] and tuple(peak[i]) != tuple(first):
                        candidate_ids.append(i); origins.append(peak[i]); limits.append(PEAK_MOVE_LIMIT)
                elif not boundary[i]:
                    candidate_ids.append(i); origins.append(peak[i]); limits.append(PEAK_MOVE_LIMIT)
            cid = np.asarray(candidate_ids, dtype=np.int64)
            if len(cid):
                origin = np.asarray(origins, dtype=np.float64)
                start = np.zeros((len(cid), width), dtype=np.float64)
                result = self.refiner.refine_batch(prepared, self.image_shape, self.settings,
                    self.refiner.precomp, self.slots[cid], origin[:, 0], origin[:, 1],
                    start, np.ones(len(cid), dtype=bool), backend="cuda")
                mark_moved_from_start(result.status, result.p, start, np.asarray(limits, dtype=np.float64))
                usable = accepted_mask(result.status) & np.isfinite(result.zncc) & (result.zncc >= self.settings.reject_zncc) & np.isfinite(result.p).all(axis=1)
                for j, i in enumerate(cid):
                    if i not in selected:
                        rows[i, 12:14] = result.status[j], result.iterations[j]
                    if not usable[j]:
                        continue
                    p = result.p[j]
                    cx, cy = origin[j, 0]+p[0], origin[j, 1]+p[3]
                    response = None
                    if self.mode == "adaptive":
                        # Round in clipped response coordinates, as the CPU does.
                        sx0, sy0 = max(0, int(rounded[i, 0])-half-sr), max(0, int(rounded[i, 1])-half-sr)
                        rx = int(round(cx-sx0-half)) + int(compact.response_bounds[i, 0])
                        ry = int(round(cy-sy0-half)) + int(compact.response_bounds[i, 2])
                        if _boundary(rx, ry, compact.response_bounds[i], rounded[i], half, sr, self.image_shape):
                            continue
                        response = (rx, ry)
                    if i not in selected or result.zncc[j] > selected[i][2]:
                        selected[i] = (cx, cy, float(result.zncc[j]), p, int(result.status[j]), int(result.iterations[j]), response)
            for i, (cx, cy, score, p, status, iterations, _) in selected.items():
                ox, oy = state["offsets"][i]
                if self.mode == "adaptive":
                    x, y = cx+(1.0+p[1])*ox+p[2]*oy, cy+p[4]*ox+(1.0+p[5])*oy
                else:
                    tx, ty = state["reference_centers"][i]
                    x, y = tx+(cx-round(tx)), ty+(cy-round(ty))
                    x += p[1]*ox+p[2]*oy
                    y += p[4]*ox+p[5]*oy
                if quadratic:
                    # The quadratic warp also bends the material point's offset.
                    bend_x, bend_y = _quadratic_offset(p, ox, oy)
                    x += bend_x
                    y += bend_y
                rows[i, 1:6] = 1, x, y, score, score
                rows[i, 6:12] = x-state["reference_centers"][i, 0], y-state["reference_centers"][i, 1], p[1], p[2], p[4], p[5]
                if quadratic:
                    rows[i, 14:20] = p[6:12]
                rows[i, 12:14] = status, iterations
            if self.mode == "adaptive" and selected:
                positions = np.zeros((self.n, 2), dtype=np.int64)
                scoring = np.zeros(self.n, dtype=bool)
                for i, item in selected.items():
                    positions[i], scoring[i] = item[-1], True
                scores = self.matcher.score_seeded_positions(image, seeds, positions, scoring, full_domain=False)
                self._capture_nonfinite_operation("score_seeded_positions")
                for i in selected:
                    rows[i, 5] = float(scores[i])
            if self.mode == "adaptive":
                return rows  # CPU adaptive has no parabola fallback after IC-GN rejection.
            failed = np.asarray([i for i in fit_ids if i not in selected], dtype=np.int64)
            if self.metadata["icgn_fallback"] == "nan":
                rows[failed, 1], rows[failed, 4] = 1, 0
                return rows
            fit_ids, method = failed, "parabola"
        else:
            method = self.method
        if len(fit_ids):
            fits = self._peak_offsets(image, state, rounded, compact, fit_ids, method,
                                     corrected=self.mode in ("adaptive", "sequential"))
            for i in fit_ids:
                dx, dy = fits[i]
                sx0, sy0 = max(0, int(rounded[i, 0])-half-sr), max(0, int(rounded[i, 1])-half-sr)
                mx = int(compact.peak_x[i])-int(compact.response_bounds[i, 0])
                my = int(compact.peak_y[i])-int(compact.response_bounds[i, 2])
                if self.mode == "sequential":
                    cx, cy = float(peak[i, 0])+dx, float(peak[i, 1])+dy
                else:
                    cx, cy = sx0+(mx+dx)+half, sy0+(my+dy)+half
                if self.mode == "adaptive":
                    x, y = cx+state["offsets"][i, 0], cy+state["offsets"][i, 1]
                else:
                    tx, ty = state["reference_centers"][i]
                    x, y = tx+(cx-round(tx)), ty+(cy-round(ty))
                score = float(compact.score[i])
                rows[i, 1:6] = 1, x, y, score, score
                rows[i, 6:12] = x-state["reference_centers"][i, 0], y-state["reference_centers"][i, 1], 0, 0, 0, 0
                if quadratic:
                    rows[i, 14:20] = 0.0  # a peak fit measures no deformation
                if self.method != "icgn":
                    rows[i, 12] = STATUS_ACCEPTED_CONVERGED
        return rows

    def _search(self, image, seeds, mask):
        compact = self.matcher.match_seeded(image, seeds, mask, full_domain=False)
        self.last_algorithm = str(compact.algorithm)
        self._capture_nonfinite_operation("match_seeded")
        if compact.actual_device != f"cuda:{self.device_index}" or compact.cpu_verified_subsets:
            raise RuntimeError("stateful point matching must execute only on CUDA")
        return compact

    def _refine(self, prepared, ids, origin_x, origin_y, initial):
        return self.refiner.refine_batch(prepared, self.image_shape, self.settings,
            self.refiner.precomp, self.slots[ids], np.asarray(origin_x, dtype=np.float64),
            np.asarray(origin_y, dtype=np.float64), np.asarray(initial, dtype=np.float64),
            np.ones(len(ids), dtype=bool), backend="cuda")

    def _usable(self, result):
        return (accepted_mask(result.status) & np.isfinite(result.zncc)
                & (result.zncc >= self.settings.reject_zncc) & np.isfinite(result.p).all(axis=1))

    def _carryover_rows(self, image, state, rounded, seeds, active, *, frame_points=None,
                        prepared=None):
        """One carry-over frame in the order of the product's _match_carryover_point.

        Returns the rows and the search kernel time. IC-GN first refines every
        submitted start without a search and keeps it when it is accepted and
        moves at most the search range from the start. The other points, and
        those whose carried ZNCC is below research_below, are searched around
        their search centre and refined from the integer peak with the start's
        gradients (bspline5 also refines competing peaks); the higher ZNCC
        wins. With icgn_fallback="parabola" a point left without either is
        fitted at its peak. Parabola and Gaussian search every point and fit
        the peak as the fixed mode does. Displacements are relative to the
        reference centre after a carried start or a fit, and to its rounded
        grid point after a search, as in the product. Status 2, 3, 4 and 9 of
        an unsolved point mean that a neighbour-seeded retry cannot help.

        The solved points are held in arrays (``solved`` and the values in
        ``warp``, ``score``, ``status``, ``iterations`` and ``kinds``) and the
        accepted starts are stored without a per-point loop; values, casts and
        precedence are those of the former per-point dictionary (worker 0.10.0).

        With the quadratic shape (the product's _carryover_start and
        _carryover_search) a start refines from (u0 - ru, its gradients, v0 -
        rv, its gradients, its six second derivatives); a searched peak from
        zero translation with the start's gradients and second derivatives
        (zero without a start), as do its competing peaks; and a parabola
        fallback keeps the start's gradients and second derivatives. Columns
        14-19 of a solved row hold its warp's second derivatives.

        Only the points in ``active`` are solved; the other rows stay failed.
        ``frame_points`` is the number of points the image matches, the
        denominator of the chunk size of the OpenCV competing-peak
        recomputation (_carryover_candidates); by default the points in
        ``active``. A caller that solves only some of an image's points with
        this procedure (the progressive chain's first-stage failures, worker
        0.14.0) passes the image's count. ``prepared`` is the image's IC-GN preparation
        (``refiner.prepare_frame``) when the caller has already made it; by
        default it is made here. The defaults give the rows of worker 0.13.0.
        """
        if frame_points is not None:
            if (isinstance(frame_points, (bool, np.bool_))
                    or not isinstance(frame_points, (int, np.integer))
                    or frame_points < np.count_nonzero(active)):
                raise ValueError("frame_points must be an integer of at least the solved points")
            frame_points = int(frame_points)
        else:
            frame_points = int(np.count_nonzero(active))
        half, sr = self.geometry.half, self.geometry.search_range
        h, w = self.image_shape
        n = self.n
        width = self._warp_width()
        quadratic = width == QUADRATIC_WARP_WIDTH
        rows = np.full((n, row_width_for(width)), np.nan, dtype=np.float64)
        rows[:, 0], rows[:, 1], rows[:, 5] = np.arange(n), 0, CARRY_FAILED
        self.last_candidate_triggered = self.last_candidate_switched = 0
        fail_status = np.full(n, STATUS_REFERENCE_OUT_OF_BOUNDS, dtype=np.int64)
        fail_iterations = np.zeros(n, dtype=np.int64)
        centres = state["reference_centers"]
        grid = np.rint(centres).astype(np.int64)
        has_start = state["has_start"].astype(bool)
        starts = state["start_warps"]
        icgn = self.method == "icgn"
        # Solution of each solved point: u, v relative to the reference
        # centre, du/dx, du/dy, dv/dx, dv/dy (then the six second derivatives
        # of a quadratic warp), its ZNCC, status, iterations, kind.
        solved = np.zeros(n, dtype=bool)
        warp = np.zeros((n, width), dtype=np.float64)
        score = np.zeros(n, dtype=np.float64)
        status = np.zeros(n, dtype=np.int64)
        iterations = np.zeros(n, dtype=np.int64)
        kinds = np.zeros(n, dtype=np.int64)
        search = active.copy()
        if icgn:
            fields = self.store.icgn_fields()
            usable = active & fields["host_usable"][self.slots]
            degenerate = active & ~usable
            fail_status[degenerate] = fields["host_status"][self.slots][degenerate]
            if prepared is None:
                prepared = self.refiner.prepare_frame(image)
            ids = np.flatnonzero(usable & has_start)
            u0, v0 = starts[ids, 0], starts[ids, 1]
            ru, rv = np.rint(u0), np.rint(v0)
            x0, y0 = grid[ids, 0] + ru, grid[ids, 1] + rv
            inside = (x0 >= half) & (x0 < w - half) & (y0 >= half) & (y0 < h - half)
            ids, u0, v0, ru, rv, x0, y0 = (a[inside] for a in (ids, u0, v0, ru, rv, x0, y0))
            if ids.size:
                initial = np.column_stack((u0 - ru, starts[ids, 2], starts[ids, 3],
                                           v0 - rv, starts[ids, 4], starts[ids, 5]))
                if quadratic:
                    # The start's second derivatives continue the warp.
                    initial = np.column_stack((initial, starts[ids, 6:12]))
                result = self._refine(prepared, ids, x0, y0, initial)
                ok = self._usable(result)
                u = (x0 + result.p[:, 0]) - centres[ids, 0]
                v = (y0 + result.p[:, 3]) - centres[ids, 1]
                with np.errstate(invalid="ignore"):
                    ok &= (np.abs(u - u0) <= sr) & (np.abs(v - v0) <= sr)
                j = np.flatnonzero(ok)
                taken = ids[j]
                solved[taken] = True
                warp[taken, 0] = u[j]
                warp[taken, 1] = v[j]
                warp[taken, 2:6] = result.p[j][:, [1, 2, 4, 5]]
                if quadratic:
                    warp[taken, 6:12] = result.p[j][:, 6:12]
                score[taken] = result.zncc[j]
                status[taken] = result.status[j]
                iterations[taken] = result.iterations[j]
                kinds[taken] = CARRY_FROM_START
            below = state["research_below"]
            kept = np.zeros(n, dtype=bool)
            with np.errstate(invalid="ignore"):
                kept[solved] = ~(np.isfinite(below[solved]) & (score[solved] < below[solved]))
            search = usable & ~kept
        search_ms = 0.0
        if np.any(search):
            compact = self._search(image, seeds, search)
            search_ms = float(compact.kernel_ms)
            found = np.flatnonzero(np.asarray(compact.valid, dtype=bool) & search)
            fail_status[search] = STATUS_SEED_INVALID  # no response inside the image
            boundary = np.zeros(n, dtype=bool)
            for i in found:
                boundary[i] = _boundary(compact.peak_x[i], compact.peak_y[i], compact.response_bounds[i],
                                        rounded[i], half, sr, self.image_shape)
            fail_status[boundary] = STATUS_SEARCH_BOUNDARY
            peaks = found[~boundary[found]]
            gradients = np.where(has_start[:, None], starts[:, 2:6], 0.0)
            # A quadratic start's second derivatives (zero without a start).
            second = (np.where(has_start[:, None], starts[:, 6:12], 0.0) if quadratic
                      else None)
            fit_ids, method = peaks, self.method
            if icgn and peaks.size:
                origin = rounded[peaks] - sr + np.column_stack((compact.peak_x[peaks], compact.peak_y[peaks]))
                ox, oy = origin[:, 0].astype(np.float64), origin[:, 1].astype(np.float64)
                initial = np.zeros((peaks.size, width), dtype=np.float64)
                initial[:, [1, 2, 4, 5]] = gradients[peaks]
                if quadratic:
                    initial[:, 6:12] = second[peaks]
                result = self._refine(prepared, peaks, ox, oy, initial)
                # A searched peak is matched in this image (the product's
                # _carryover_search); a carried start above is not.
                mark_moved_from_start(result.status, result.p, initial)
                ok = self._usable(result)
                fail_status[peaks] = result.status
                fail_iterations[peaks] = result.iterations
                switched = (self._carryover_candidates(image, state, rounded, compact, peaks[ok],
                                                       result.zncc[ok], initial[ok], prepared,
                                                       frame_points)
                            if self.carry_candidates and np.any(ok) else {})
                for j in np.flatnonzero(ok):
                    i = int(peaks[j])
                    x0j, y0j, p, zncc, row_status, row_iterations = switched.get(i, (
                        ox[j], oy[j], result.p[j], float(result.zncc[j]),
                        int(result.status[j]), int(result.iterations[j])))
                    if solved[i] and not zncc > score[i]:
                        continue
                    solved[i] = True
                    warp[i, :6] = ((x0j + p[0]) - grid[i, 0], (y0j + p[3]) - grid[i, 1],
                                   p[1], p[2], p[4], p[5])
                    if quadratic:
                        warp[i, 6:12] = p[6:12]
                    score[i] = zncc
                    status[i] = row_status
                    iterations[i] = row_iterations
                    kinds[i] = CARRY_FROM_SEARCH
                fit_ids = peaks[~solved[peaks]].astype(np.int64)
                if self.metadata["icgn_fallback"] != "parabola":
                    fit_ids = fit_ids[:0]
                method = "parabola"
            if fit_ids.size:
                fits = self._peak_offsets(image, state, rounded, compact, fit_ids, method, corrected=False)
                for i in fit_ids:
                    i = int(i)
                    dx, dy = fits[i]
                    sx0, sy0 = max(0, int(rounded[i, 0])-half-sr), max(0, int(rounded[i, 1])-half-sr)
                    mx = int(compact.peak_x[i])-int(compact.response_bounds[i, 0])
                    my = int(compact.peak_y[i])-int(compact.response_bounds[i, 2])
                    cx, cy = sx0+(mx+dx)+half, sy0+(my+dy)+half
                    tx, ty = centres[i]
                    x, y = tx+(cx-round(tx)), ty+(cy-round(ty))
                    if icgn:
                        ux, uy, vx, vy = gradients[i]
                        kind, row_status = CARRY_FALLBACK_FIT, int(fail_status[i])
                    else:
                        ux = uy = vx = vy = 0.0
                        kind, row_status = CARRY_PEAK_FIT, STATUS_ACCEPTED_CONVERGED
                    solved[i] = True
                    warp[i, :6] = (x-tx, y-ty, ux, uy, vx, vy)
                    if quadratic:
                        # The peak fit measures no deformation: the start's
                        # second derivatives are carried as its gradients are.
                        warp[i, 6:12] = second[i]
                    score[i] = float(compact.score[i])
                    status[i] = row_status
                    iterations[i] = int(fail_iterations[i])
                    kinds[i] = kind
        rows[:, 12], rows[:, 13] = fail_status, fail_iterations
        taken = np.flatnonzero(solved)
        rows[taken, 1] = 1
        rows[taken, 2] = centres[taken, 0] + warp[taken, 0]
        rows[taken, 3] = centres[taken, 1] + warp[taken, 1]
        rows[taken, 4] = score[taken]
        rows[taken, 5] = kinds[taken]
        rows[taken, 6:12] = warp[taken, :6]
        if quadratic:
            rows[taken, 14:20] = warp[taken, 6:12]
        rows[taken, 12] = status[taken]
        rows[taken, 13] = iterations[taken]
        return rows, search_ms

    def _carryover_candidates(self, image, state, rounded, compact, ids, zncc, initial, prepared,
                              frame_points):
        """Refine the competing integer peaks of accepted searched points.

        The gates of the product's _icgn_candidate_switch: a second peak
        within candidate_trigger_delta of the first triggers, every candidate
        starts from the point's own start, and the best accepted candidate
        replaces rank 1 only with candidate_min_zncc and candidate_min_gain
        more ZNCC. Returns ``{i: (x0, y0, p, zncc, status, iterations)}``.
        As in the fixed-reference route, the OpenCV recomputation runs in
        chunks of max(64, 10 %) of the image's matched points
        (``frame_points``), not of the few points a carry-over image searches
        (candidate_recompute_chunk); every point that needs it is recomputed.
        """
        from .opencv_policy import seeded_integer_candidates
        s = self.settings
        score = np.asarray(compact.score, dtype=np.float64)[ids]
        outside = np.asarray(compact.outside_max, dtype=np.float64)[ids]
        pre_ids = ids[np.isfinite(score)
                      & (outside >= score - s.candidate_trigger_delta - CANDIDATE_BOUND_SLACK)]
        if not pre_ids.size:
            return {}
        position = {int(i): k for k, i in enumerate(ids)}
        found = recompute_candidates_in_chunks(
            lambda part: seeded_integer_candidates(
                image, state["templates"], rounded, self.geometry, part,
                compact.peak_x, compact.peak_y, compact.response_bounds,
                limit=s.candidate_limit, exclusion_radius=s.candidate_exclusion_radius),
            pre_ids, int(frame_points))
        rows, cells = [], []
        for raw_i, (rank1, candidates) in zip(pre_ids, found):
            if not candidates or candidates[0][2] < rank1 - s.candidate_trigger_delta:
                continue
            for x, y, _value in candidates:
                rows.append(int(raw_i))
                cells.append((x, y))
        if not rows:
            return {}
        # Points whose competing peaks are refined (state 1 or 2 on the CPU).
        self.last_candidate_triggered = len(set(rows))
        rows = np.asarray(rows, dtype=np.int64)
        cells = np.asarray(cells, dtype=np.int64)
        probe = CompactZNCCResult(
            peak_x=cells[:, 0].astype(np.int32), peak_y=cells[:, 1].astype(np.int32),
            score=np.zeros(len(rows), dtype=np.float32), cross=np.zeros((len(rows), 5), dtype=np.float32),
            valid=np.ones(len(rows), dtype=bool), actual_device="candidate", chunk_size=1,
            kernel_ms=0.0, response_bounds=np.asarray(compact.response_bounds)[rows])
        keep = ~search_boundary_mask(probe, self.geometry, rounded[rows, 0], rounded[rows, 1],
                                     self.image_shape)
        rows, cells = rows[keep], cells[keep]
        if not rows.size:
            return {}
        x0 = (rounded[rows, 0] + (cells[:, 0] - self.geometry.search_range)).astype(np.float64)
        y0 = (rounded[rows, 1] + (cells[:, 1] - self.geometry.search_range)).astype(np.float64)
        start = initial[[position[int(i)] for i in rows]]
        result = self._refine(prepared, rows, x0, y0, start)
        # Each competing peak is a start matched in this image.
        mark_moved_from_start(result.status, result.p, start)
        ok = self._usable(result)
        best = {}
        for j, raw_i in enumerate(rows):
            i = int(raw_i)
            if ok[j] and (i not in best or float(result.zncc[j]) > float(result.zncc[best[i]])):
                best[i] = j
        switched = {}
        for i, j in best.items():
            z = float(result.zncc[j])
            if z >= s.candidate_min_zncc and z >= float(zncc[position[i]]) + s.candidate_min_gain:
                switched[i] = (x0[j], y0[j], result.p[j], z,
                               int(result.status[j]), int(result.iterations[j]))
        self.last_candidate_switched = len(switched)
        return switched

    def _capture_nonfinite_operation(self, operation):
        # Matcher diagnostics describe one call. A later translation-score call
        # can select fewer points, so it must not erase an earlier masked match.
        if not hasattr(self, "_nonfinite_operations"):
            self._nonfinite_operations = []
        self._nonfinite_operations.append({"operation": operation,
            **dict(getattr(self.matcher, "last_nonfinite_preprocessing", {}) or {})})

    def _nonfinite_record(self):
        operations = [dict(item) for item in getattr(self, "_nonfinite_operations", [])]
        used = any(item.get("method", "none") != "none" for item in operations)
        return dict(method="dummy_nonfinite_propagation" if used else "none",
            used=used, count_scope="sum_over_operations_not_unique_points",
            operation_count=len(operations),
            affected_subsets=sum(int(item.get("affected_subsets", 0)) for item in operations),
            masked_response_cells=sum(int(item.get("masked_response_cells", 0)) for item in operations),
            cpu_preprocessing_ms=sum(float(item.get("cpu_preprocessing_ms", 0)) for item in operations),
            cpu_real_image_correlation=any(bool(item.get("cpu_real_image_correlation", False)) for item in operations),
            operations=operations)

    def execution_record(self):
        return dict(selected_backend="cuda-fused", selected_engine="fused", fused_qualified=True,
            numerical_mode="fast", input_dtype="float32", image_edge_policy="one_sided",
            session_failed=self.failed, processed_frames=self.processed_frames, attempt_id=self.attempt_id,
            status="failed" if self.failed else self.phase, last_actual_device=f"cuda:{self.device_index}",
            last_algorithm=self.last_algorithm, last_cpu_verified_subsets=0, last_kernel_ms=self.last_kernel_ms,
            nonfinite_preprocessing=self._nonfinite_record(),
            subpixel_method=self.method, last_subpixel_method=self.method,
            stateful={"schema_version": 1, "mode": self.mode, "session_id": self.metadata["session_id"],
                      "signature": self.metadata["signature"], "state_epoch": self.epoch,
                      "frame_index": self.frame_index, "physical_rows": 2*self.n},
            icgn=None if self.refiner is None else dict(interpolation=self.settings.interpolation,
                shape=self._shape(),
                actual_device=f"cuda:{self.device_index}", accepted_count=self.last_accepted,
                kernel_ms=float(self.refiner.last_kernel_ms), prefilter_ms=float(getattr(self.refiner, "last_prefilter_ms", 0)),
                retry_rounds=self.last_retry_rounds, rescued=self.last_rescued,
                candidate_switch=bool(getattr(self, "carry_candidates", False)),
                candidate_triggered=int(getattr(self, "last_candidate_triggered", 0)),
                candidate_switched=int(getattr(self, "last_candidate_switched", 0))))

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.store is not None:
            self.store.fence()  # retain borrowed pointers if synchronization fails
        try:
            if self.refiner is not None:
                self.refiner.close()
        finally:
            try:
                if self.matcher is not None:
                    self.matcher.close()
            finally:
                if self.store is not None:
                    self.store.close()
