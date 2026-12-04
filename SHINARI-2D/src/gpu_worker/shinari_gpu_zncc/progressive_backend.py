"""Fixed-reference progressive ZNCC searches and final IC-GN on CUDA.

CPU NumPy fits the three-point peaks and schedules the stages. The ordinary
one-sided image-edge helper also recomputes a few subpixel scores on CPU.
"""

from dataclasses import replace

import numpy as np

from .contracts import ZNCCGeometry
from .errors import UnsupportedWorkloadError, ZNCCExecutionError
from .execution import AdaptiveZNCCSession, ShinariICGNFrame
from .fused_backend import CupyFusedZNCCMatcher
from .icgn_reference import (
    ICGNFrameResult, STATUS_SEED_INVALID, accepted_mask, mark_moved_from_start, p_width,
    rows_from_result, run_fixed_reference_icgn,
)
from .reference import matched_centers_from_compact, subpixel_offsets_from_cross


def normalize_progressive_config(value, target, capture):
    """Validate an explicit wire configuration without importing product code."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"subset_sequence", "refine_search_radii"}:
        raise ValueError("progressive must contain subset_sequence and refine_search_radii")
    def integers(key):
        values = value[key]
        if not isinstance(values, (tuple, list)) or not values:
            raise ValueError(f"progressive.{key} must be a nonempty sequence")
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in values):
            raise ValueError(f"progressive.{key} must contain integers")
        return tuple(int(v) for v in values)
    sizes, radii = integers("subset_sequence"), integers("refine_search_radii")
    if (len(sizes) < 2 or sizes[-1] != target or any(v < 1 or v % 2 != 1 for v in sizes)
            or any(b >= a for a, b in zip(sizes, sizes[1:]))):
        raise ValueError("progressive subset_sequence must descend through odd sizes to target")
    if (any(v <= 0 for v in radii) or any(b <= a for a, b in zip(radii, radii[1:]))
            or radii[-1] > capture):
        raise ValueError("progressive radii must increase within the capture radius")
    return {"subset_sequence": list(sizes), "refine_search_radii": list(radii)}


class ProgressiveZNCCSession(AdaptiveZNCCSession):
    """CPU scheduling, CUDA ZNCC and final CUDA IC-GN at each selected size.

    Rows reuse the twelve-column accepted/rejected transport. In this mode
    status zero means an accepted progressive match; whether IC-GN refined or
    retained that match is stated separately in progressive diagnostics.
    Affine gradients are zero in progressive rows: progressive strain uses the grid.
    With IC-GN, rows that fell back to the ordinary target-size match keep that match's
    status (0 or 1) and gradients; the product does not read the gradient columns here.
    The final IC-GN follows ``icgn_settings.shape``; it starts from the
    chain's (u, v) with zero gradients and, for the quadratic shape, zero
    second derivatives, as the product's _progressive_icgn_refine_one does.
    """

    def __init__(self, reference, centers, *, progressive, **kwargs):
        self.progressive_config = normalize_progressive_config(
            progressive, kwargs["subset_size"], kwargs["search_range"])
        if self.progressive_config is None:
            raise ValueError("progressive configuration is required")
        self.stage_matchers = {}
        self.selected_icgn_sessions = {}
        self.last_progressive = {}
        super().__init__(reference, centers, **kwargs)
        try:
            if self.decision.selected_backend != "cuda-fused" or self.numerical_mode.value != "fast":
                raise UnsupportedWorkloadError("progressive matching requires accelerated fast CUDA")
            self.reference = np.array(reference, copy=True)
            self.centers = np.array(centers, dtype=np.float64, copy=True)
            if not np.array_equal(self.centers, np.rint(self.centers)):
                raise UnsupportedWorkloadError("progressive reference centers must be integer pixels")
            sizes = self.progressive_config["subset_sequence"]
            radii = self.progressive_config["refine_search_radii"]
            geometries = [(sizes[0], self.geometry.search_range)]
            geometries += [(s, r) for s in sizes[1:] for r in radii]
            for size, radius in geometries:
                self.stage_matchers[size, radius] = CupyFusedZNCCMatcher(
                    reference, centers, ZNCCGeometry(size, radius),
                    options=self.adapter.matcher.options)
            # Flat templates must fail a stage, rather than accept the fused
            # kernel's OpenCV-compatible constant-template score of one.
            self.stage_texture = {}
            for key, matcher in self.stage_matchers.items():
                texture = np.zeros(len(centers), dtype=bool)
                texture[matcher.valid_indices] = matcher.template_norm.get() > 1.0e-12
                self.stage_texture[key] = texture
            if self.icgn_session is not None:
                self.selected_icgn_sessions[self.geometry.subset_size] = self.icgn_session
        except BaseException:
            self.close()
            raise

    def _stage(self, current, size, radius, seed, active):
        """Return accepted displacement, boundary-only retries, and failure names."""
        matcher = self.stage_matchers[size, radius]
        capture = self.geometry.search_range
        shift = np.rint(self.centers + seed) - self.centers
        within = np.all((shift - radius >= -capture) & (shift + radius <= capture), axis=1)
        texture = self.stage_texture[size, radius]
        compact = matcher.match_seeded(current, seed, active & within & texture)
        valid = compact.valid
        boundary = valid & ((compact.peak_x == 0) | (compact.peak_y == 0)
                            | (compact.peak_x == 2 * radius) | (compact.peak_y == 2 * radius))
        ox, oy = subpixel_offsets_from_cross(compact, matcher.geometry,
                    "parabola" if self.subpixel_method == "icgn" else self.subpixel_method)
        displacement = shift + np.column_stack((compact.peak_x - radius + ox,
                                               compact.peak_y - radius + oy))
        finite = np.all(np.isfinite(displacement), axis=1)
        bounded = np.all(np.abs(displacement) <= capture + 1.0e-6, axis=1)
        accepted = valid & ~boundary & finite & bounded
        # The CPU checks reference/current extraction bounds before reference
        # texture. A missing larger template is a geometry failure, not a flat
        # template, and must retain the same diagnostic/fallback reason.
        half = matcher.geometry.half
        height, width = current.shape
        reference_fits = ((self.centers[:, 0] - half >= 0)
                          & (self.centers[:, 1] - half >= 0)
                          & (self.centers[:, 0] + half + 1 <= width)
                          & (self.centers[:, 1] + half + 1 <= height))
        search_centers = self.centers + shift
        search_fits = ((search_centers[:, 0] - half - radius >= 0)
                       & (search_centers[:, 1] - half - radius >= 0)
                       & (search_centers[:, 0] + half + radius + 1 <= width)
                       & (search_centers[:, 1] + half + radius + 1 <= height))
        reasons = np.full(len(seed), "ok", dtype=object)
        reasons[active & ~valid] = "full_search_domain_outside_image"
        reasons[active & reference_fits & search_fits & ~texture] = "reference_subset_is_flat"
        reasons[active & ~within] = "local_search_exceeds_capture_bounds"
        reasons[boundary] = "best_peak_on_search_boundary"
        reasons[valid & ~boundary & ~finite] = "nonfinite_subpixel_peak"
        reasons[valid & ~boundary & finite & ~bounded] = "subpixel_peak_exceeds_capture_bounds"
        return compact, accepted, boundary, displacement, reasons

    def _selected_icgn(self, size):
        if size not in self.selected_icgn_sessions:
            from .icgn_backend import FixedReferenceICGNSession
            self.selected_icgn_sessions[size] = FixedReferenceICGNSession(
                self.reference, self.centers[:, 0].astype(np.int64),
                self.centers[:, 1].astype(np.int64), size, self.icgn_settings,
                device_index=self.adapter.matcher.options.device_index)
        return self.selected_icgn_sessions[size]

    def process_frame(self, current, *, subpixel_method="parabola"):
        if self._failed:
            raise ZNCCExecutionError("failed progressive CUDA session cannot continue")
        if subpixel_method != self.subpixel_method:
            raise ValueError("progressive subpixel method changed after initialization")
        try:
            frame = self._process_progressive(current)
        except Exception as exc:
            self._failed, self.status = True, "failed"
            self.failure_reason = f"{type(exc).__name__}: {exc}"
            raise
        self.processed_frames += 1
        self.status, self.failure_reason = "running", ""
        self.last_actual_device = frame.compact.actual_device
        self.last_algorithm = frame.compact.algorithm
        self.last_kernel_ms = frame.compact.kernel_ms
        self.last_subpixel_method = subpixel_method
        self.last_icgn_accepted_count = frame.accepted_count
        return frame

    def _process_progressive(self, current):
        n = len(self.centers)
        sizes = self.progressive_config["subset_sequence"]
        radii = self.progressive_config["refine_search_radii"]
        seed = np.zeros((n, 2), dtype=np.float64)
        selected = np.zeros(n, dtype=np.uint32)
        score = np.full(n, np.nan)
        active = np.ones(n, dtype=bool)
        failures = np.full(n, "", dtype=object)
        total_kernel_ms, expansions = 0.0, 0
        stage_counts = []
        for stage_index, size in enumerate(sizes):
            pending = active.copy()
            succeeded = np.zeros(n, dtype=bool)
            stage_seed = seed.copy()
            stage_radii = (self.geometry.search_range,) if stage_index == 0 else radii
            attempts = []
            for radius_index, radius in enumerate(stage_radii):
                if not np.any(pending):
                    break
                if radius_index:
                    expansions += int(pending.sum())
                compact, accept, boundary, disp, reason = self._stage(
                    current, size, radius, stage_seed, pending)
                total_kernel_ms += compact.kernel_ms
                attempts.append({"radius": radius, "point_count": int(pending.sum())})
                seed[accept], score[accept], selected[accept] = disp[accept], compact.score[accept], size
                succeeded |= accept
                failed = pending & ~accept
                failures[failed] = [f"subset_{size}:{v}" for v in reason[failed]]
                pending = pending & boundary
            active = succeeded
            stage_counts.append({"subset_size": size, "accepted_count": int(succeeded.sum()),
                                 "attempts": attempts})
        retained = selected > 0
        fallback = ~retained
        rows = np.full((n, 12), np.nan, dtype=np.float64)
        rows[:, 0], rows[:, 10], rows[:, 11] = np.arange(n), STATUS_SEED_INVALID, 0
        rows[retained, 1:3] = seed[retained]
        rows[retained, 3:5] = self.centers[retained] + seed[retained]
        rows[retained, 5] = score[retained]
        rows[retained, 6:10], rows[retained, 10] = 0, 0
        # The ordinary target fallback permits clipped image-edge searches.
        fallback_compact = self.adapter.matcher.match_seeded(
            current, np.zeros_like(seed), fallback, full_domain=False)
        total_kernel_ms += fallback_compact.kernel_ms
        refinements, refined = 0, 0
        icgn_ms = 0.0
        if self.subpixel_method == "icgn":
            for size in np.unique(selected[retained]):
                session = self._selected_icgn(int(size))
                indices = np.flatnonzero(retained & (selected == size))
                prepared = session.prepare_frame(current)
                initial = np.zeros((len(indices), p_width(self.icgn_settings.shape)),
                                   dtype=np.float64)
                initial[:, 0], initial[:, 3] = seed[indices, 0], seed[indices, 1]
                result = session.refine_batch(
                    prepared, current.shape, self.icgn_settings, session.precomp, indices,
                    self.centers[indices, 0], self.centers[indices, 1], initial,
                    np.ones(len(indices), dtype=bool))
                # The progressive match is a start matched in this image; a
                # rejected refinement keeps that match, as on the CPU.
                mark_moved_from_start(result.status, result.p, initial)
                keep = accepted_mask(result.status)
                refinements += len(indices)
                refined += int(keep.sum())
                good = indices[keep]
                rows[good, 1], rows[good, 2] = result.p[keep, 0], result.p[keep, 3]
                rows[good, 3:5] = self.centers[good] + rows[good, 1:3]
                rows[good, 5] = result.zncc[keep]
                rows[good, 11] = result.iterations[keep]
                icgn_ms += session.last_kernel_ms
            if np.any(fallback):
                session = self.icgn_session
                prepared = session.prepare_frame(current)
                result = run_fixed_reference_icgn(
                    fallback_compact, self.geometry, self.centers, session.precomp,
                    prepared, current.shape, replace(self.icgn_settings, seed_retry=False),
                    refine=session.refine_batch)
                fallback_rows = rows_from_result(result, self.centers,
                    session.precomp.center_x, session.precomp.center_y)
                rows[fallback] = fallback_rows[fallback]
                icgn_ms += session.last_kernel_ms
        else:
            cx, cy, u, v = matched_centers_from_compact(
                fallback_compact, self.geometry, self.subpixel_method, self.centers)
            from .reference import refine_image_edge_axes
            if self.image_edge_policy == "one_sided":
                refine_image_edge_axes(self.reference, current, self.centers, self.geometry,
                                       self.subpixel_method, fallback_compact, cx, cy, u, v)
            from .icgn_reference import search_boundary_mask
            boundary = search_boundary_mask(fallback_compact, self.geometry,
                self.centers[:, 0].astype(np.int64), self.centers[:, 1].astype(np.int64), current.shape)
            good = fallback_compact.valid & ~boundary
            rows[good, 1:6] = np.column_stack((u, v, cx, cy, fallback_compact.score))[good]
            rows[good, 6:10], rows[good, 10] = 0, 0
            rows[fallback & boundary, 10] = 9
        accepted = accepted_mask(rows[:, 10])
        selected[fallback & accepted] = self.geometry.subset_size
        fallback_reasons = {}
        for reason in failures[fallback]:
            fallback_reasons[str(reason)] = fallback_reasons.get(str(reason), 0) + 1
        target_count = int(active.sum())
        diag = {
            "point_count": n, "progressive_success_count": int(retained.sum()),
            "target_subset_success_count": target_count,
            "intermediate_subset_return_count": int(retained.sum()) - target_count,
            "single_pass_fallback_count": int(fallback.sum()),
            "single_pass_fallback_success_count": int((fallback & accepted).sum()),
            "single_pass_fallback_failure_count": int((fallback & ~accepted).sum()),
            "boundary_expansion_count": expansions, "fallback_reasons": fallback_reasons,
        }
        if self.subpixel_method == "icgn":
            diag.update(icgn_refinement_attempt_count=refinements,
                        icgn_refinement_success_count=refined,
                        icgn_refinement_retained_count=refinements - refined)
        self.last_progressive = {"config": self.progressive_config,
            "selected_subset_sizes": selected.tolist(), "diagnostics": diag, "stages": stage_counts,
            "numerical_device": "cuda", "row_status_semantics": "progressive-match-v1"}
        self.last_icgn_kernel_ms = icgn_ms
        # Compact is used for execution metadata only in this frame; rows hold
        # the per-point outcomes of multiple geometries, not one peak surface.
        metadata = replace(fallback_compact, kernel_ms=total_kernel_ms)
        icgn_settings = getattr(self, "icgn_settings", None)
        width = p_width(icgn_settings.shape) if icgn_settings is not None else 6
        result = ICGNFrameResult(self.centers[:, 0], self.centers[:, 1],
            np.zeros((n, width)), rows[:, 5], rows[:, 10].astype(np.uint8),
            rows[:, 11].astype(np.int32), 0, 0)
        return ShinariICGNFrame(rows=rows, compact=metadata, result=result, kernel_ms=icgn_ms)

    def execution_record(self):
        record = super().execution_record()
        record["progressive"] = self.last_progressive or {
            "config": self.progressive_config, "numerical_device": "cuda",
            "row_status_semantics": "progressive-match-v1"}
        return record

    def close(self):
        for matcher in self.stage_matchers.values():
            matcher.close()
        self.stage_matchers.clear()
        for session in self.selected_icgn_sessions.values():
            if session is not getattr(self, "icgn_session", None):
                session.close()
        self.selected_icgn_sessions.clear()
        if hasattr(self, "adapter"):
            super().close()
