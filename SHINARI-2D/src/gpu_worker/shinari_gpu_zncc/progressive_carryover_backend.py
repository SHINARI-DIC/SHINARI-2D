"""Progressive subset reduction combined with the carry-over on CUDA (worker 0.14.0).

The product's chain (dic_engine._match_progressive_carryover_point, the order
of 1.23.0) runs per point; this stateful carry-over session runs the same
steps for all points of an image at once.

IC-GN: every point whose target template lies inside the image runs the
progressive chain first. The capture range is centred on the point's start
(its predicted displacement rounded to whole pixels; the grid point without
a start) and the stages fit the parabola. At every stage of a point with a
start, the reference template is warped by the start's four first
derivatives. The worker's CPU decides with the product's rules
(progressive_warp: template_warp_inverse gives A^-1, warp_footprints the
footprint test of warped_reference_template) and finds the footprint boxes
that hold a non-finite reference pixel; zero gradients, an
orientation-reversing warp and a warped footprint outside the image match
the plain template. A CUDA kernel (CudaTemplateWarp) interpolates the
reference, put on the device once per session as float64 with its
non-finite pixels set to the median of the finite ones, at the warped pixel
positions with Keys' cubic kernel (a = -0.75) in float64; a box with a
non-finite pixel gives a template of NaN. The product's
CPU uses the same kernel through OpenCV, which rounds the positions to
1/32 px and sums in float32, so the two templates differ by that rounding.
Within an image, the
first template made for a point also gives the later, smaller stages by its
centre; on the GPU the
session judges each stage's warped templates flat (float64 standard
deviation at most 1e-12, the stage then fails) and gives the others to the
stage matchers. The last
accepted subset is refined once by IC-GN from the chain's displacement and
the start's gradients (a quadratic start also gives its six second
derivatives; zero without a start): the target size with the parent's
refiner and its submitted templates, every other size with a session of
that size cut from the reference image. The refinement is the point's value
(kind 5). A rejected refinement keeps the chain's value with
icgn_fallback="parabola" (kind 6) and is missing otherwise. A point whose
first, largest stage fails is solved by the parent's carry-over procedure
(StatefulZNCCSession._carryover_rows), with all points of the image as the
denominator of its competing-peak recomputation chunk.

Parabola/Gaussian (the order of 1.20.0): the parent's procedure first
searches the points that have a start; the chain, with the selected peak
fit and the plain templates, then runs for the points without a start and
for those whose search failed (kind 5 when it selects a subset). A point
without a start whose first stage fails is searched by the parent's
procedure around its grid point.

The CUDA ZNCC kernel matches each stage and IC-GN refines; NumPy on the
worker's CPU schedules the stages and fits the peaks. Every whole-pixel and
bounds decision uses the product's formulas: the capture origin and search
centres round as Python's round does, a stage displacement adds the whole
pixels before the subpixel offset, and the stop reasons follow the order of
progressive_dic.match_seeded_subset. Each match also returns one chain record
row per point (stateful_protocol.CHAIN_COLUMNS) in ``last_chain``.

The stage matchers of one subset size share one set of plain template
arrays. An image's warped templates are written into a copy of that set,
made from the plain set again for every image, and the plain set is put back
after the stage, so no warped template outlives its image and stage.

The execution record's ``progressive`` section also keeps the order in
which the IC-GN sessions of the sizes were made (the target size's first)
and the number of launches of a size larger than the session made last.
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, replace

import numpy as np

from .contracts import ZNCCGeometry
from .errors import UnsupportedWorkloadError
from .icgn_reference import (
    STATUS_ACCEPTED_CONVERGED, STATUS_REFERENCE_OUT_OF_BOUNDS, mark_moved_from_start, p_width,
)
from .progressive_backend import normalize_progressive_config
from .progressive_warp import (
    FLAT_STD_LIMIT, WARP_KERNEL_NAME, WARP_KERNEL_THREADS, boxes_hold_nonfinite,
    bspline5_fill_nonfinite, keys_warp_kernel_source, nonfinite_integral, warp_footprints,
    warp_inverses,
)
from .reference import subpixel_offsets_from_cross
from .stateful_backend import StatefulZNCCSession
from .stateful_protocol import (
    CARRY_FAILED, CARRY_FROM_PROGRESSIVE, CARRY_PROGRESSIVE_FALLBACK_FIT,
    CHAIN_DTYPE, CHAIN_ICGN_ACCEPTED, CHAIN_ICGN_ATTEMPTED, CHAIN_REASON_CAPTURE,
    CHAIN_REASON_FLAT, CHAIN_REASON_NONFINITE, CHAIN_REASON_OUTSIDE_IMAGE,
    CHAIN_REASON_PEAK_CAPTURE, CHAIN_REASON_SEARCH_BOUNDARY, CHAIN_RETAINED,
    CHAIN_RETRYABLE, CHAIN_WIDTH, QUADRATIC_WARP_WIDTH, row_width_for,
)

# The four template arrays a CupyFusedZNCCMatcher gathers per point
# (fused_backend: match_seeded gathers them by the row of the point in
# valid_indices).
STAGE_TEMPLATE_KEYS = ("templates", "template_norm", "template_sum", "template_inv_norm")
# A warped template that is not flat but whose values span at most this
# fraction of their magnitude (at least 1) is counted as nearly constant (for
# example a saturated region warped near its edge). Counted on the GPU for the
# execution record only; nothing depends on it.
NEAR_CONSTANT_RELATIVE = 1.0e-5
ROW_STATUS_SEMANTICS = "progressive-carryover-v1"
# The warped templates: the CUDA kernel, Keys' cubic kernel (a = -0.75) in
# float64 at positions that are not rounded (CudaTemplateWarp).
TEMPLATE_SOURCE = "cuda-keys-f64"


def template_statistics(xp, raw):
    """The matcher fields of float32 templates ``raw`` (m, s, s), as CupySlotStore.stage makes them.

    ``xp`` is the array module of ``raw`` (CuPy on the worker). Same float32
    operations and order as the fused matcher's initialization: zero-mean
    templates, their norm and sum, zero for a finite constant template, and
    the reciprocal norm (NaN for a non-finite norm, zero for a zero norm).
    """
    zm = raw - raw.mean(axis=(1, 2), keepdims=True)
    norm = xp.sqrt((zm * zm).sum(axis=(1, 2)))
    tsum = zm.sum(axis=(1, 2))
    raw_min, raw_max = raw.min(axis=(1, 2)), raw.max(axis=(1, 2))
    constant = xp.isfinite(raw_min) & (raw_min == raw_max)
    norm[constant] = xp.float32(0)
    tsum[constant] = xp.float32(0)
    inv_norm = xp.where(xp.isfinite(norm), xp.float32(0), xp.float32(np.nan))
    positive = xp.isfinite(norm) & (norm > 0)
    inv_norm[positive] = xp.float32(1.0) / norm[positive]
    return {"templates": zm, "template_norm": norm, "template_sum": tsum,
            "template_inv_norm": inv_norm}


def _host(array):
    """A NumPy copy of a CuPy or NumPy array."""
    getter = getattr(array, "get", None)
    return np.asarray(getter() if callable(getter) else array)


class CudaTemplateWarp:
    """The CUDA kernel that makes the warped templates of the chain (worker 0.14.0).

    Made once per session from the float32 reference image: the reference
    as float64 with every non-finite pixel set to the median of the finite
    ones (progressive_warp.bspline5_fill_nonfinite, the values of
    progressive_warp.KeysReference.image) on the device (``image``), the
    integral image of its non-finite pixels on the host (``table``,
    progressive_warp.nonfinite_integral) and the compiled kernel
    (progressive_warp.keys_warp_kernel_source: Keys' cubic kernel, a = -0.75,
    in float64; one text for every subset size and IC-GN interpolation, no
    shared memory). ``templates`` makes the templates of k points inside the
    image. progressive_warp.HostTemplateWarp is its NumPy twin; a CUDA
    test fixes the two to each other bit for bit on a real GPU.
    """

    def __init__(self, reference, *, device_index=0):
        import cupy

        image = np.asarray(reference)
        if image.ndim != 2 or image.dtype != np.float32:
            raise ValueError("the reference must be a float32 image")
        self.cp = cupy
        self.device_index = int(device_index)
        self.shape = (int(image.shape[0]), int(image.shape[1]))
        self.table = nonfinite_integral(image)
        self.table.flags.writeable = False
        self.has_nonfinite = bool(self.table[-1, -1])
        self.image = self.kernel = None
        self.closed = False
        with cupy.cuda.Device(self.device_index):
            self.image = cupy.asarray(np.ascontiguousarray(bspline5_fill_nonfinite(image),
                                                           dtype=np.float64))
            self.kernel = cupy.RawKernel(keys_warp_kernel_source(), WARP_KERNEL_NAME,
                                         options=("--std=c++14",))
            self.kernel.compile()
            cupy.cuda.get_current_stream().synchronize()

    def templates(self, centers, subset_size, inverses, nonfinite):
        """``(templates, kernel_ms)`` of k points: float32 (k, s, s) on the device.

        ``centers`` are integer reference centres (x, y), ``inverses`` A^-1
        (float64, k x 2 x 2) and ``nonfinite`` the points whose footprint box
        holds a non-finite reference pixel (every pixel NaN). The kernel's
        time comes from CUDA events.
        """
        if self.closed:
            raise RuntimeError("the template warp is closed")
        cp = self.cp
        ss = int(subset_size)
        centres = np.asarray(centers)
        k = len(centres)
        values = np.asarray(inverses)
        bad = np.asarray(nonfinite)
        if (ss < 1 or ss % 2 != 1 or centres.shape != (k, 2) or centres.dtype.kind not in "iu"
                or values.dtype != np.float64 or values.shape != (k, 2, 2)
                or bad.dtype != np.bool_ or bad.shape != (k,)):
            raise ValueError("templates need integer (k, 2) centres, float64 (k, 2, 2) "
                             "inverses, k non-finite flags and an odd subset size")
        height, width = self.shape
        with cp.cuda.Device(self.device_index):
            out = cp.empty((k, ss, ss), dtype=cp.float32)
            if not k:
                return out, 0.0
            centre_x = cp.asarray(np.ascontiguousarray(centres[:, 0], dtype=np.int32))
            centre_y = cp.asarray(np.ascontiguousarray(centres[:, 1], dtype=np.int32))
            inverse = cp.asarray(np.ascontiguousarray(values.reshape(k, 4)))
            flags = cp.asarray(np.ascontiguousarray(bad, dtype=np.uint8))
            start = cp.cuda.Event()
            end = cp.cuda.Event()
            start.record()
            self.kernel((k,), (WARP_KERNEL_THREADS,),
                        (self.image, np.int32(height), np.int32(width), np.int32(k),
                         np.int32(ss), centre_x, centre_y, inverse, flags, out))
            end.record()
            end.synchronize()
            return out, float(cp.cuda.get_elapsed_time(start, end))

    def close(self):
        self.image = self.kernel = None
        self.closed = True


@dataclass
class ChainResult:
    """The chains of one image (arrays over all points of the session).

    ``points`` ran the chain. ``selected`` is the last accepted subset size
    (0 when the first stage failed), ``displacement`` and ``correlation``
    that stage's displacement (relative to the grid point) and ZNCC.
    ``reason`` is the CHAIN_REASON_* of the stage that stopped a chain short
    of the target (0 otherwise), ``expansions`` the retries with a wider
    radius after a peak on the search boundary.
    """

    points: np.ndarray
    selected: np.ndarray
    displacement: np.ndarray
    correlation: np.ndarray
    reason: np.ndarray
    expansions: np.ndarray
    stages: list

    def record(self, target, flags=None):
        """The chain record (stateful_protocol.CHAIN_COLUMNS) of these chains."""
        n = len(self.points)
        chain = np.zeros((n, CHAIN_WIDTH), dtype=CHAIN_DTYPE)
        ran = self.points
        chain[ran, 0] = 1
        chain[ran, 1] = self.selected[ran]
        reached = ran & (self.selected == target)
        chain[reached, 2] = 1
        stopped = ran & ~reached
        chain[stopped, 3] = self.reason[stopped]
        chain[ran, 4] = self.expansions[ran]
        if flags is not None:
            chain[ran, 5] = flags[ran]
        return chain


class ProgressiveCarryoverSession(StatefulZNCCSession):
    """The stateful carry-over session with the progressive chain of each point.

    ``progressive`` is the wire configuration of progressive_backend
    (``subset_sequence`` ending at the target subset size,
    ``refine_search_radii``); the other arguments are those of
    StatefulZNCCSession, whose metadata must give the carry-over mode
    without global motion compensation. After each match, ``last_chain``
    holds the image's chain record and ``last_chain_detail`` the chains'
    displacements and correlations.
    """

    def __init__(self, reference, centers, *, progressive, **kwargs):
        config = normalize_progressive_config(progressive, kwargs.get("subset_size"),
                                              kwargs.get("search_range"))
        if config is None:
            raise ValueError("progressive configuration is required")
        super().__init__(reference, centers, **kwargs)
        try:
            self._initialize_progressive(reference, centers, config, kwargs["fused_options"])
        except BaseException:
            self.failed = True
            self.close()
            raise

    # ------------------------------------------------------------ set-up
    def _initialize_progressive(self, reference, centers, config, fused_options):
        """The progressive part of the session, after the parent's initialization."""
        if self.mode != "carryover" or self.metadata["global_motion_comp"]:
            raise ValueError("the progressive chain needs the carry-over mode without "
                             "global motion compensation")
        self.progressive_config = config
        self.sizes = tuple(int(v) for v in config["subset_sequence"])
        self.radii = tuple(int(v) for v in config["refine_search_radii"])
        self.stage_matchers = {}
        self.size_refiners = {}
        self._stage_plain = {}
        self._stage_keys = {}
        self._stage_positions = {}
        self._stage_fits = {}
        self._stage_texture = {}
        self._frame_templates = {}
        self._warp = None
        self.last_chain = None
        self.last_chain_detail = None
        self.last_progressive = {}
        # The IC-GN sessions in the order they were made: the parent's refiner
        # of the target size first, then a size's session when a chain first
        # selects it (_refine_size).
        self.icgn_session_order = [int(self.ss)] if self.method == "icgn" else []
        self.larger_session_launches = 0
        image = np.asarray(reference)
        if image.ndim != 2 or image.dtype != np.float32:
            raise ValueError("the reference must be a float32 image")
        self.reference = np.array(image, dtype=np.float32, copy=True, order="C")
        self.reference.flags.writeable = False
        values = np.array(centers, dtype=np.float64, copy=True)
        if values.shape != (self.n, 2) or not np.all(np.isfinite(values)):
            raise ValueError("centers must be a finite (N, 2) array")
        if not np.array_equal(values, np.rint(values)):
            raise UnsupportedWorkloadError("progressive reference centers must be integer pixels")
        values.flags.writeable = False
        self.centers = values
        self.grid = values.astype(np.int64)
        self._release_template_cache()
        self._check_reference_binding()
        self._xp = self._array_module()
        options = replace(fused_options, track_outside_max=False)
        capture = self.geometry.search_range
        for index, size in enumerate(self.sizes):
            keys = [(size, capture)] if index == 0 else [(size, radius) for radius in self.radii]
            for key in keys:
                self.stage_matchers[key] = self._new_stage_matcher(key[0], key[1], options)
            self._share_stage_templates(size, keys)
        self._check_device_memory()
        if self.method == "icgn":
            self._warp = self._new_template_warp()

    def _check_reference_binding(self):
        """The reference image must give the submitted target templates byte for byte.

        The warped templates read the reference image directly, so a reference
        that differs from the templates the engine sent (and the parent's
        IC-GN refines) fails the session here.
        """
        ss = self.ss
        half = ss // 2
        height, width = self.reference.shape
        cx, cy = self.grid[:, 0], self.grid[:, 1]
        fits = (cx - half >= 0) & (cy - half >= 0) & (cx + half + 1 <= width) & (cy + half + 1 <= height)
        if not np.array_equal(self.state["template_valid"].astype(bool), fits):
            raise ValueError("template_valid does not follow the reference grid")
        if not np.array_equal(self.state["reference_centers"], self.centers):
            raise ValueError("reference_centers differ from the session's centres")
        offsets = np.arange(-half, half + 1)
        ids = np.flatnonzero(fits)
        for start in range(0, len(ids), 4096):
            chunk = ids[start:start + 4096]
            cut = self.reference[cy[chunk][:, None, None] + offsets[None, :, None],
                                 cx[chunk][:, None, None] + offsets[None, None, :]]
            if not np.array_equal(cut.view(np.uint32), self.state["templates"][chunk].view(np.uint32)):
                raise ValueError("the reference image does not give the submitted templates")

    def _array_module(self):
        import cupy
        return cupy

    def _device(self):
        """The CUDA device context of the session's arrays (none for NumPy)."""
        if self._xp is np:
            return contextlib.nullcontext()
        return self._xp.cuda.Device(self.device_index)

    def _new_stage_matcher(self, size, radius, options):
        from .fused_backend import CupyFusedZNCCMatcher
        return CupyFusedZNCCMatcher(self.reference, self.centers, ZNCCGeometry(size, radius),
                                    options=options)

    def _new_size_refiner(self, size):
        from .icgn_backend import FixedReferenceICGNSession
        return FixedReferenceICGNSession(self.reference, self.grid[:, 0], self.grid[:, 1], size,
                                         self.settings, device_index=self.device_index)

    def _new_template_warp(self):
        """The maker of the warped templates (IC-GN only): the CUDA kernel."""
        return CudaTemplateWarp(self.reference, device_index=self.device_index)

    def _share_stage_templates(self, size, keys):
        """Let the matchers of one size share the plain template arrays of the first."""
        primary = self.stage_matchers[keys[0]]
        valid_indices = np.asarray(primary.valid_indices, dtype=np.int64)
        for key in keys[1:]:
            if not np.array_equal(np.asarray(self.stage_matchers[key].valid_indices), valid_indices):
                raise ValueError("stage matchers of one subset size must share their templates")
        plain = {name: getattr(primary, name) for name in STAGE_TEMPLATE_KEYS}
        for key in keys[1:]:
            matcher = self.stage_matchers[key]
            for name in STAGE_TEMPLATE_KEYS:
                setattr(matcher, name, plain[name])
            self._release_unused(matcher)
        positions = np.full(self.n, -1, dtype=np.int64)
        positions[valid_indices] = np.arange(len(valid_indices), dtype=np.int64)
        fits = positions >= 0
        # Flat templates fail their stage rather than take the fused kernel's
        # OpenCV-compatible constant-template score of one (progressive_backend).
        texture = np.zeros(self.n, dtype=bool)
        texture[valid_indices] = _host(plain["template_norm"]) > 1.0e-12
        self._stage_plain[size] = plain
        self._stage_keys[size] = tuple(keys)
        self._stage_positions[size] = positions
        self._stage_fits[size] = fits
        self._stage_texture[size] = texture

    def _release_unused(self, matcher):
        """Return the device memory of a matcher's replaced template arrays."""
        pool = getattr(matcher, "memory_pool", None)
        if pool is not None:
            with matcher.device:
                pool.free_all_blocks()

    def _device_free_bytes(self):
        with self._device():
            free, _total = self._xp.cuda.runtime.memGetInfo()
        return int(free)

    def memory_estimate(self):
        """Device bytes the session needs beyond its stage matchers (checked before the rest).

        An image's work: the largest stage's copy of its template set and the
        gathered copy in match_seeded. With IC-GN also the warped templates
        (the image's crop sources, at most one template of the first size per
        point, and a stage's templates with their statistics, two float32
        arrays of the largest stage), the float64 reference that the warped
        templates read (one float64 per pixel, put there after this check), and
        the IC-GN sessions of the sizes other than the target (created when a
        chain first selects them): per point and pixel three float64 arrays,
        the inverse Hessian, and the current image with its B-spline
        coefficients.
        """
        height, width = self.image_shape
        per_point = {size: int(np.count_nonzero(self._stage_fits[size])) for size in self.sizes}
        working = max(2 * per_point[size] * (size * size + 3) * 4 for size in self.sizes)
        icgn = 0
        if self.method == "icgn":
            first = self.sizes[0]
            working += per_point[self.sizes[-1]] * first * first * 4
            working += max(2 * per_point[size] * size * size * 4 for size in self.sizes)
            icgn += height * width * 8
            hinv = p_width(self.settings.shape) ** 2
            for size in self.sizes:
                if size != self.ss:
                    icgn += self.n * (3 * size * size + hinv + 2) * 8 + height * width * 28
        return working + icgn

    def _check_device_memory(self):
        """Refuse the session when this GPU's free memory cannot hold an image's work.

        The code out_of_memory is the one an allocation that fails gives; the
        engine reports it as a shortage of GPU memory (reason gpu_memory) and
        the automatic mode analyses on the CPU.
        """
        free = self._device_free_bytes()
        if free is None:
            return
        needed = self.memory_estimate()
        if needed > free:
            raise UnsupportedWorkloadError(
                "progressive carry-over needs more GPU memory than is free: "
                f"{needed} > {free} bytes", code="out_of_memory",
                detail={"required_bytes": int(needed), "free_bytes": int(free)})

    # ------------------------------------------------------------ templates
    def _install_stage_templates(self, size, ids, raw):
        """Give the matchers of ``size`` the plain templates with ``raw`` at points ``ids``.

        ``raw`` holds the warped float32 templates of ``ids`` (len(ids) x
        size x size) on the session's device, where _stage_templates makes
        them; nothing goes through the host. Their statistics are written into
        a copy of the plain set, made from the plain one every time, so a
        template warped for an earlier image or stage is never matched again.
        """
        plain = self._stage_plain[size]
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size:
            xp = self._xp
            if (not isinstance(raw, xp.ndarray) or raw.dtype != np.float32
                    or tuple(raw.shape) != (ids.size, size, size)):
                raise ValueError("warped templates must be float32 (k, size, size) arrays "
                                 "on the session's device")
            with self._device():
                statistics = template_statistics(xp, raw)
                rows = xp.asarray(self._stage_positions[size][ids])
                arrays = {name: plain[name].copy() for name in STAGE_TEMPLATE_KEYS}
                for name in STAGE_TEMPLATE_KEYS:
                    arrays[name][rows] = statistics[name]
        else:
            arrays = plain
        for key in self._stage_keys[size]:
            matcher = self.stage_matchers[key]
            for name in STAGE_TEMPLATE_KEYS:
                setattr(matcher, name, arrays[name])
        self._frame_templates[size] = (ids.copy(), raw)

    def _restore_stage_templates(self, size):
        """Put the plain templates back into the matchers of ``size``."""
        plain = self._stage_plain.get(size)
        if plain is not None:
            for key in self._stage_keys[size]:
                matcher = self.stage_matchers.get(key)
                if matcher is not None:
                    for name in STAGE_TEMPLATE_KEYS:
                        setattr(matcher, name, plain[name])
        self._frame_templates.pop(size, None)

    def _release_template_cache(self):
        """Forget the crop sources (_stage_templates); the end of every image's chain."""
        self._crop_sources = []
        self._crop_source = np.full(self.n, -1, dtype=np.int64)
        self._crop_size = np.zeros(self.n, dtype=np.int64)
        self._crop_row = np.zeros(self.n, dtype=np.int64)
        self._crop_inverse = np.zeros((self.n, 2, 2), dtype=np.float64)

    def _synchronize(self):
        """Wait for the session's GPU work (nothing to wait for with NumPy arrays)."""
        if self._xp is not np:
            with self._device():
                self._xp.cuda.get_current_stream().synchronize()

    def _cropped_templates(self, size, applied, cropped, made, new):
        """The templates of ``applied`` (sorted): ``new`` for ``made``, cuts for ``cropped``.

        A cut is the centre ``size`` square of the crop source of a point,
        a template of a larger size made for the same point and A^-1 at an
        earlier stage of the image: the same pixel offsets sample the same
        positions, so the cut is bit for bit the template made at ``size``.
        """
        xp = self._xp
        if not cropped.size:
            return new
        templates = xp.empty((applied.size, size, size), dtype=xp.float32)
        if made.size:
            templates[xp.asarray(np.searchsorted(applied, made))] = new
        sources = self._crop_source[cropped]
        for source in np.unique(sources).tolist():
            group = cropped[sources == source]
            big, array = self._crop_sources[source]
            first = (big - size) // 2
            rows = xp.asarray(self._crop_row[group])
            templates[xp.asarray(np.searchsorted(applied, group))] = \
                array[rows, first:first + size, first:first + size]
        return templates

    def _near_constant_count(self, templates):
        """Templates whose values span at most NEAR_CONSTANT_RELATIVE of their magnitude (at least 1)."""
        xp = self._xp
        if not templates.shape[0]:
            return 0
        low = templates.min(axis=(1, 2)).astype(xp.float64)
        high = templates.max(axis=(1, 2)).astype(xp.float64)
        scale = xp.maximum(xp.maximum(xp.abs(low), xp.abs(high)), 1.0)
        return int(xp.count_nonzero((high - low) <= NEAR_CONSTANT_RELATIVE * scale))

    def _stage_templates(self, size, pending, inverses, warp, stage):
        """Warp the templates of ``size`` for the pending points; return the flat ones.

        A point warps when it has a start whose gradients give A^-1
        (``warp``), its plain template fits the image and is not flat (the
        product checks both first). On the worker's CPU: a point whose
        template was made earlier in the image for the same A^-1, inside the
        image and without a non-finite pixel, is cut from it (crop); every
        other point takes the product's footprint test (warp_footprints;
        outside the image it matches the plain template) and the non-finite
        test of its box. On the GPU: the kernel makes the templates of the
        points inside (NaN for a box with a non-finite pixel), the crops are
        cut, and a template whose float64 standard deviation is at most
        FLAT_STD_LIMIT is flat (the stage fails there, as in the product);
        _install_stage_templates gives the others to the stage's matchers.
        ``stage`` records the counts and the times: the CPU decisions, the
        kernel (CUDA events) and the rest (crops, flatness, statistics and
        installation).
        """
        flat = np.zeros(self.n, dtype=bool)
        ids = np.flatnonzero(pending & warp & self._stage_fits[size] & self._stage_texture[size])
        stage.update(warped_count=0, warp_outside_count=0, warped_flat_count=0,
                     near_constant_warped_count=0, warp_kernel_count=0, warp_cropped_count=0,
                     warp_nonfinite_count=0, warp_cpu_ms=0.0, warp_kernel_ms=0.0,
                     warp_install_ms=0.0)
        if not ids.size:
            self._install_stage_templates(size, ids[:0], None)
            return flat
        started = time.perf_counter()
        source = self._crop_source[ids]
        reuse = (source >= 0) & (self._crop_size[ids] >= size)
        if reuse.any():
            # A template depends only on the reference, the centre and A^-1.
            reuse &= np.all(self._crop_inverse[ids].reshape(-1, 4).view(np.uint64)
                            == inverses[ids].reshape(-1, 4).view(np.uint64), axis=1)
        cropped, fresh = ids[reuse], ids[~reuse]
        inside, boxes = warp_footprints(self.grid[fresh], size, inverses[fresh], self.image_shape)
        made = fresh[inside]
        if made.size and self._warp.has_nonfinite:
            nonfinite = boxes_hold_nonfinite(self._warp.table, boxes[inside])
        else:
            nonfinite = np.zeros(made.size, dtype=bool)
        applied = np.sort(np.concatenate((cropped, made)))
        cpu_ms = (time.perf_counter() - started) * 1000.0
        stage.update(warp_outside_count=int(np.count_nonzero(~inside)),
                     warp_kernel_count=int(made.size), warp_cropped_count=int(cropped.size),
                     warp_nonfinite_count=int(np.count_nonzero(nonfinite)), warp_cpu_ms=cpu_ms)
        if not applied.size:
            self._install_stage_templates(size, applied, None)
            return flat
        xp = self._xp
        with self._device():
            new, kernel_ms = self._warp.templates(self.grid[made], size, inverses[made], nonfinite)
            started = time.perf_counter()
            templates = self._cropped_templates(size, applied, cropped, made, new)
            keep = ~nonfinite
            if keep.any():
                # Crop sources for the later stages of this image.
                kept = new if keep.all() else new[xp.asarray(np.flatnonzero(keep))]
                points = made[keep]
                self._crop_source[points] = len(self._crop_sources)
                self._crop_size[points] = size
                self._crop_row[points] = np.arange(points.size)
                self._crop_inverse[points] = inverses[points]
                self._crop_sources.append((size, kept))
            is_flat = _host(xp.std(templates, axis=(1, 2), dtype=xp.float64) <= FLAT_STD_LIMIT)
            use = ~is_flat
            flat[applied[is_flat]] = True
            if use.all():
                matched = templates
            else:
                matched = templates[xp.asarray(np.flatnonzero(use))]
            near = self._near_constant_count(matched)
            self._install_stage_templates(size, applied[use], matched)
            self._synchronize()
        stage.update(warped_count=int(np.count_nonzero(use)),
                     warped_flat_count=int(np.count_nonzero(is_flat)),
                     near_constant_warped_count=near, warp_kernel_ms=float(kernel_ms),
                     warp_install_ms=(time.perf_counter() - started) * 1000.0)
        return flat

    # ------------------------------------------------------------ chain
    def _capture_origins(self, predicted, has_start):
        """The capture origin of each point: its prediction rounded to whole pixels.

        As progressive_dic.match_progressive_point: round(centre + prediction)
        - centre, halves to even; the grid point (0, 0) without a start.
        """
        origin = np.zeros((self.n, 2), dtype=np.int64)
        origin[has_start] = (np.rint(self.centers[has_start] + predicted[has_start])
                             - self.centers[has_start]).astype(np.int64)
        return origin

    def _seeded_stage(self, image, size, radius, seed, mask, origin, flat, fit):
        """One stage attempt at ``size`` and search radius ``radius`` for the points ``mask``.

        The product's match_seeded_subset for every point at once: the search
        window is centred on the grid point plus the seed rounded to whole
        pixels; it must lie within ``capture`` of the capture origin, inside
        the image with the reference template, and the template (plain, or
        warped when installed) must not be flat (``flat`` marks a flat warped
        one). The integer peak is the CUDA kernel's (smallest row-major index
        among equal scores, as numpy.argmax). The displacement adds the whole
        pixels before the subpixel offset of the peak fit ``fit``; a peak on
        the search boundary, a non-finite displacement or one beyond the
        capture range from the origin fails. Returns ``(accepted, boundary,
        displacement, score, reasons, kernel_ms)``; ``reasons`` holds the
        CHAIN_REASON_* of each failed point of ``mask``, in the product's
        order of checks.
        """
        n = self.n
        matcher = self.stage_matchers[size, radius]
        capture = self.geometry.search_range
        half = size // 2
        height, width = image.shape
        shift = np.rint(self.centers + seed) - self.centers
        relative = shift - origin
        within = np.all((relative - radius >= -capture) & (relative + radius <= capture), axis=1)
        search = self.centers + shift
        window = ((search[:, 0] - half - radius >= 0) & (search[:, 1] - half - radius >= 0)
                  & (search[:, 0] + half + radius + 1 <= width)
                  & (search[:, 1] + half + radius + 1 <= height))
        domain = self._stage_fits[size] & window
        flat_template = ~self._stage_texture[size] | flat
        request = mask & within & domain & ~flat_template
        displacement = np.full((n, 2), np.nan, dtype=np.float64)
        score = np.full(n, np.nan, dtype=np.float64)
        valid = np.zeros(n, dtype=bool)
        boundary = np.zeros(n, dtype=bool)
        kernel_ms = 0.0
        if np.any(request):
            compact = matcher.match_seeded(image, seed, request)
            self._record_stage_call(matcher, compact)
            kernel_ms = float(compact.kernel_ms)
            valid = np.asarray(compact.valid, dtype=bool) & request
            peak_x = np.asarray(compact.peak_x, dtype=np.int64)
            peak_y = np.asarray(compact.peak_y, dtype=np.int64)
            edge = 2 * radius
            boundary = valid & ((peak_x == 0) | (peak_y == 0) | (peak_x == edge) | (peak_y == edge))
            ox, oy = subpixel_offsets_from_cross(compact, matcher.geometry, fit)
            # The product: float(left + peak + half - centre) + subpixel offset.
            whole_x = shift[:, 0] + (peak_x - radius)
            whole_y = shift[:, 1] + (peak_y - radius)
            displacement[valid, 0] = whole_x[valid] + ox[valid]
            displacement[valid, 1] = whole_y[valid] + oy[valid]
            score[valid] = np.asarray(compact.score, dtype=np.float64)[valid]
        finite = np.all(np.isfinite(displacement), axis=1)
        with np.errstate(invalid="ignore"):
            bounded = np.all(np.abs(displacement - origin) <= capture + 1.0e-6, axis=1)
        accepted = valid & ~boundary & finite & bounded
        reasons = np.zeros(n, dtype=np.int32)
        reasons[mask & ~valid] = CHAIN_REASON_OUTSIDE_IMAGE
        reasons[mask & domain & flat_template] = CHAIN_REASON_FLAT
        reasons[mask & ~within] = CHAIN_REASON_CAPTURE
        reasons[boundary] = CHAIN_REASON_SEARCH_BOUNDARY
        reasons[valid & ~boundary & ~finite] = CHAIN_REASON_NONFINITE
        reasons[valid & ~boundary & finite & ~bounded] = CHAIN_REASON_PEAK_CAPTURE
        return accepted, boundary, displacement, score, reasons, kernel_ms

    def _record_stage_call(self, matcher, compact):
        """Record a stage's kernel as the parent's search does; CUDA only.

        The execution record's ``last_algorithm`` then names the fused kernel
        even when no point of the image reaches the parent's search, and a
        stage's non-finite preprocessing is reported with the others.
        """
        self.last_algorithm = str(compact.algorithm)
        if not hasattr(self, "_nonfinite_operations"):
            self._nonfinite_operations = []
        self._nonfinite_operations.append({"operation": "progressive_stage",
            **dict(getattr(matcher, "last_nonfinite_preprocessing", {}) or {})})
        if compact.actual_device != f"cuda:{self.device_index}" or compact.cpu_verified_subsets:
            raise RuntimeError("progressive stages must execute only on CUDA")

    def _run_chain(self, image, points, predicted, origin, inverses, warp, fit):
        """The progressive chain of the points ``points`` (progressive_dic.match_progressive_point).

        The first stage searches the whole capture range around the
        prediction (zero without a start); each later stage starts from the
        preceding displacement and widens its radius only for a peak on the
        search boundary. ``inverses``/``warp`` give each point's A^-1 for the
        warped templates (IC-GN only).
        """
        n = self.n
        capture = self.geometry.search_range
        selected = np.zeros(n, dtype=np.int32)
        displacement = np.zeros((n, 2), dtype=np.float64)
        correlation = np.full(n, np.nan, dtype=np.float64)
        reason = np.zeros(n, dtype=np.int32)
        expansions = np.zeros(n, dtype=np.int32)
        stages = []
        alive = points.copy()
        seed = np.where(points[:, None], predicted, 0.0)
        kernel_ms = 0.0
        try:
            for index, size in enumerate(self.sizes):
                if not np.any(alive):
                    break
                stage = {"subset_size": int(size), "attempts": []}
                pending = alive.copy()
                succeeded = np.zeros(n, dtype=bool)
                stage_seed = seed.copy()
                radii = (capture,) if index == 0 else self.radii
                flat = self._stage_templates(size, pending, inverses, warp, stage)
                try:
                    for radius_index, radius in enumerate(radii):
                        if not np.any(pending):
                            break
                        if radius_index:
                            expansions[pending] += 1
                        accept, boundary, values, score, why, ms = self._seeded_stage(
                            image, size, radius, stage_seed, pending, origin, flat, fit)
                        kernel_ms += ms
                        stage["attempts"].append({"radius": int(radius),
                                                  "point_count": int(np.count_nonzero(pending))})
                        displacement[accept] = values[accept]
                        correlation[accept] = score[accept]
                        selected[accept] = size
                        succeeded |= accept
                        failed = pending & ~accept
                        reason[failed] = why[failed]
                        pending &= boundary
                finally:
                    self._restore_stage_templates(size)
                stage["accepted_count"] = int(np.count_nonzero(succeeded))
                stages.append(stage)
                alive = succeeded
                seed = displacement
        finally:
            # The crop sources serve this image only.
            self._release_template_cache()
        result = ChainResult(points.copy(), selected, displacement, correlation, reason,
                             expansions, stages)
        return result, kernel_ms

    # ------------------------------------------------------------ frames
    def _carryover_rows(self, image, state, rounded, seeds, active, *, frame_points=None,
                        prepared=None):
        """One image of the combined route (called by StatefulZNCCSession.match)."""
        if frame_points is not None or prepared is not None:
            raise ValueError("the progressive carry-over session solves whole images")
        started = time.perf_counter()
        self.last_chain = self.last_chain_detail = None
        self.last_candidate_triggered = self.last_candidate_switched = 0
        timing = {"stage_kernel_ms": 0.0, "size_icgn_prepare_ms": 0.0}
        if self.method == "icgn":
            rows, chain, flags, search_ms = self._icgn_rows(image, state, rounded, seeds, active,
                                                            timing)
        else:
            rows, chain, flags, search_ms = self._peak_rows(image, state, rounded, seeds, active,
                                                            timing)
        self.last_chain = chain.record(self.ss, flags)
        self.last_chain_detail = {"selected": chain.selected.copy(),
                                  "displacement": chain.displacement.copy(),
                                  "correlation": chain.correlation.copy()}
        self.last_progressive = {
            **self._progressive_record_base(),
            "chain_point_count": int(np.count_nonzero(chain.points)),
            "stages": chain.stages,
            # The warped templates' time: the worker's CPU decisions, the kernel
            # (CUDA events), and the crops, flatness, statistics and installation.
            **{name: sum(float(stage.get(name, 0.0)) for stage in chain.stages)
               for name in ("warp_cpu_ms", "warp_kernel_ms", "warp_install_ms")},
            "stage_kernel_ms": float(timing["stage_kernel_ms"]),
            "size_icgn_prepare_ms": float(timing["size_icgn_prepare_ms"]),
            "frame_ms": (time.perf_counter() - started) * 1000.0,
        }
        return rows, search_ms + float(timing["stage_kernel_ms"])

    def _progressive_record_base(self):
        """The ``progressive`` section of the execution record without an image's counts."""
        order = [int(size) for size in getattr(self, "icgn_session_order", [])]
        return {"config": getattr(self, "progressive_config", None), "numerical_device": "cuda",
                "row_status_semantics": ROW_STATUS_SEMANTICS, "template_source": TEMPLATE_SOURCE,
                "icgn_session_creation_order": order,
                "intermediate_subset_sizes": sorted(order[1:]),
                "larger_session_launches_after_smaller_creation":
                    int(getattr(self, "larger_session_launches", 0))}

    def _empty_rows(self):
        rows = np.full((self.n, row_width_for(self._warp_width())), np.nan, dtype=np.float64)
        rows[:, 0], rows[:, 1], rows[:, 5] = np.arange(self.n), 0, CARRY_FAILED
        rows[:, 12], rows[:, 13] = STATUS_REFERENCE_OUT_OF_BOUNDS, 0
        return rows

    def _starts(self, state):
        has_start = state["has_start"].astype(bool)
        starts = state["start_warps"]
        predicted = np.zeros((self.n, 2), dtype=np.float64)
        predicted[has_start] = starts[has_start, :2]
        return has_start, starts, predicted

    def _icgn_rows(self, image, state, rounded, seeds, active, timing):
        """IC-GN: every point runs the warped chain; its last subset is refined once."""
        n = self.n
        width = self._warp_width()
        quadratic = width == QUADRATIC_WARP_WIDTH
        has_start, starts, predicted = self._starts(state)
        points = active.copy()
        origin = self._capture_origins(predicted, has_start)
        inverses = np.zeros((n, 2, 2), dtype=np.float64)
        warp = np.zeros(n, dtype=bool)
        warped_ids = np.flatnonzero(points & has_start)
        if warped_ids.size:
            inverses[warped_ids], warp[warped_ids] = warp_inverses(starts[warped_ids, 2:6])
        chain, kernel_ms = self._run_chain(image, points, predicted, origin, inverses, warp,
                                           "parabola")
        timing["stage_kernel_ms"] += kernel_ms
        rows = self._empty_rows()
        frame_points = int(np.count_nonzero(active))
        selected = chain.selected
        first_failed = points & (selected == 0)
        picked = points & (selected > 0)
        prepared = None
        if np.any(first_failed) or np.any(picked & (selected == self.ss)):
            prepared = self.refiner.prepare_frame(image)
        search_ms = 0.0
        if np.any(first_failed):
            # The first stage failed: the carry-over procedure alone, its
            # competing-peak recomputation chunked over every matched point of
            # the image.
            carried, search_ms = StatefulZNCCSession._carryover_rows(
                self, image, state, rounded, seeds, first_failed, frame_points=frame_points,
                prepared=prepared)
            rows[first_failed] = carried[first_failed]
        flags = np.zeros(n, dtype=np.int32)
        if not np.any(picked):
            return rows, chain, flags, search_ms
        gradients = np.where(has_start[:, None], starts[:, 2:6], 0.0)
        second = np.where(has_start[:, None], starts[:, 6:12], 0.0) if quadratic else None
        # The product's retryable of a missing chain row: its target template
        # is not degenerate.
        target_usable = self.store.icgn_fields()["host_usable"][self.slots]
        fallback = self.metadata["icgn_fallback"]
        centres = state["reference_centers"]
        for size in sorted({int(v) for v in selected[picked]}, reverse=True):
            ids = np.flatnonzero(picked & (selected == size))
            initial = np.zeros((ids.size, width), dtype=np.float64)
            initial[:, 0] = chain.displacement[ids, 0]
            initial[:, 3] = chain.displacement[ids, 1]
            initial[:, [1, 2, 4, 5]] = gradients[ids]
            if quadratic:
                initial[:, 6:12] = second[ids]
            # The warp origin is the grid point, as the product's
            # _progressive_icgn_refine_warp.
            ox, oy = self.centers[ids, 0], self.centers[ids, 1]
            if size == self.ss:
                result = self._refine(prepared, ids, ox, oy, initial)
            else:
                result = self._refine_size(size, image, ids, ox, oy, initial, timing)
            # The chain's displacement is a start matched in this image (the
            # product's _progressive_icgn_refine_warp).
            mark_moved_from_start(result.status, result.p, initial)
            ok = self._usable(result)
            flags[ids] |= CHAIN_ICGN_ATTEMPTED
            taken, kept = ids[ok], ids[~ok]
            p = result.p
            flags[taken] |= CHAIN_ICGN_ACCEPTED
            # The refined warp relative to the grid point is the point's value.
            rows[taken, 1] = 1
            rows[taken, 6] = p[ok, 0]
            rows[taken, 7] = p[ok, 3]
            rows[taken, 8:12] = p[ok][:, [1, 2, 4, 5]]
            rows[taken, 4] = result.zncc[ok]
            rows[taken, 5] = CARRY_FROM_PROGRESSIVE
            if quadratic:
                rows[taken, 14:20] = p[ok, 6:12]
            rows[taken, 12] = result.status[ok]
            rows[taken, 13] = result.iterations[ok]
            # A rejected refinement: the rejected IC-GN's status and iterations,
            # as the parent's fallback fit (kind 4) keeps them.
            rows[kept, 12] = result.status[~ok]
            rows[kept, 13] = result.iterations[~ok]
            if fallback == "parabola":
                flags[kept] |= CHAIN_RETAINED
                rows[kept, 1] = 1
                rows[kept, 6:8] = chain.displacement[kept]
                rows[kept, 8:12] = gradients[kept]
                rows[kept, 4] = chain.correlation[kept]
                rows[kept, 5] = CARRY_PROGRESSIVE_FALLBACK_FIT
                if quadratic:
                    rows[kept, 14:20] = second[kept]
            else:
                flags[kept[target_usable[kept]]] |= CHAIN_RETRYABLE
        solved = picked & (rows[:, 1] == 1)
        rows[solved, 2] = centres[solved, 0] + rows[solved, 6]
        rows[solved, 3] = centres[solved, 1] + rows[solved, 7]
        return rows, chain, flags, search_ms

    def _note_icgn_launch(self, size):
        """Count a launch of an existing IC-GN session larger than the session made last.

        Sessions of different sizes share one CUDA function; up to 1.24.0 the
        session made last set its dynamic shared-memory limit, so such a
        launch failed (FixedReferenceICGNSession.refine_batch now sets the
        limit before every launch).
        """
        if self.icgn_session_order and size > self.icgn_session_order[-1]:
            self.larger_session_launches += 1

    def _refine(self, prepared, ids, origin_x, origin_y, initial):
        """The target size's IC-GN (the parent's refiner), noted in the session order."""
        if len(ids):
            self._note_icgn_launch(int(self.ss))
        return StatefulZNCCSession._refine(self, prepared, ids, origin_x, origin_y, initial)

    def _refine_size(self, size, image, ids, origin_x, origin_y, initial, timing):
        """IC-GN at a subset size other than the target, from the reference image."""
        refiner = self.size_refiners.get(size)
        if refiner is None:
            refiner = self.size_refiners[size] = self._new_size_refiner(size)
            self.icgn_session_order.append(int(size))
        elif len(ids):
            self._note_icgn_launch(int(size))
        started = time.perf_counter()
        prepared = refiner.prepare_frame(image)
        timing["size_icgn_prepare_ms"] += (time.perf_counter() - started) * 1000.0
        result = refiner.refine_batch(
            prepared, self.image_shape, self.settings, refiner.precomp, ids,
            np.asarray(origin_x, dtype=np.float64), np.asarray(origin_y, dtype=np.float64),
            np.asarray(initial, dtype=np.float64), np.ones(len(ids), dtype=bool))
        timing["stage_kernel_ms"] += float(getattr(refiner, "last_kernel_ms", 0.0))
        return result

    def _peak_rows(self, image, state, rounded, seeds, active, timing):
        """Parabola/Gaussian in the order of 1.20.0."""
        has_start, _starts, predicted = self._starts(state)
        frame_points = int(np.count_nonzero(active))
        rows = self._empty_rows()
        search_ms = 0.0
        searched = active & has_start
        if np.any(searched):
            # A point with a start keeps the search around it when it succeeds.
            fitted, ms = StatefulZNCCSession._carryover_rows(
                self, image, state, rounded, seeds, searched, frame_points=frame_points)
            search_ms += ms
            rows[searched] = fitted[searched]
        # The product runs the chain for every other point, also for one whose
        # target template leaves the image (its first stage fails).
        base = state["active"].astype(bool) & ~state["lost"].astype(bool)
        points = base & (rows[:, 1] != 1)
        origin = self._capture_origins(predicted, has_start)
        no_warp = np.zeros(self.n, dtype=bool)
        chain, kernel_ms = self._run_chain(image, points, predicted, origin,
                                           np.zeros((self.n, 2, 2), dtype=np.float64), no_warp,
                                           self.method)
        timing["stage_kernel_ms"] += kernel_ms
        picked = points & (chain.selected > 0)
        centres = state["reference_centers"]
        rows[picked, 1] = 1
        rows[picked, 6:8] = chain.displacement[picked]
        rows[picked, 2] = centres[picked, 0] + rows[picked, 6]
        rows[picked, 3] = centres[picked, 1] + rows[picked, 7]
        rows[picked, 4] = chain.correlation[picked]
        rows[picked, 5] = CARRY_FROM_PROGRESSIVE
        rows[picked, 8:12] = 0.0
        rows[picked, 12], rows[picked, 13] = STATUS_ACCEPTED_CONVERGED, 0
        # A point without a start whose first stage failed: the search around
        # its grid point (a point with a start keeps its failed search).
        retry = points & (chain.selected == 0) & ~has_start & active
        if np.any(retry):
            fitted, ms = StatefulZNCCSession._carryover_rows(
                self, image, state, rounded, seeds, retry, frame_points=frame_points)
            search_ms += ms
            rows[retry] = fitted[retry]
        return rows, chain, None, search_ms

    # ------------------------------------------------------------ records
    def execution_record(self):
        record = super().execution_record()
        if self.last_progressive:
            # The session order grows after an image's record was made.
            record["progressive"] = {**self.last_progressive, **self._progressive_record_base()}
        else:
            record["progressive"] = self._progressive_record_base()
        return record

    def close(self):
        if self.closed:
            return
        try:
            warp = getattr(self, "_warp", None)
            if warp is not None:
                warp.close()
                self._warp = None
            if hasattr(self, "_crop_sources"):
                self._release_template_cache()
            for refiner in getattr(self, "size_refiners", {}).values():
                refiner.close()
            if hasattr(self, "size_refiners"):
                self.size_refiners.clear()
            matchers = getattr(self, "stage_matchers", {})
            keys = getattr(self, "_stage_keys", {})
            if hasattr(self, "_stage_plain"):
                self._stage_plain.clear()
            # Matchers that borrowed a size's plain arrays close before the one
            # that made them.
            order = [key for size_keys in keys.values() for key in reversed(size_keys)]
            order += [key for key in matchers if key not in order]
            for key in order:
                matcher = matchers.get(key)
                if matcher is not None:
                    matcher.close()
            matchers.clear()
        finally:
            super().close()


__all__ = ["ProgressiveCarryoverSession", "ChainResult", "CudaTemplateWarp", "template_statistics",
           "ROW_STATUS_SEMANTICS", "TEMPLATE_SOURCE"]
