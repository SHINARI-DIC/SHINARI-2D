"""GPU check Q01-Q06: progressive reduction combined with the incremental initial guess.

One case per capability key "progressive:carryover:<solver>": Q01 parabola,
Q02 Gaussian, Q03 IC-GN bspline3, Q04 IC-GN bspline5, Q05 and Q06 the same
two with the quadratic shape function (worker 0.14.0, SHINARI-2D 1.25.0).
Run with the product Python inside the guarded qualification session
(qualify_product.ps1, stage 12). Each variant of a case runs the product's
frame sequence twice on the same fixed images, on the CPU (the comparison
partner, below) and with GPU required, and compares every image's results,
kept subset sizes, progressive diagnostics, carry-over counts and carry-over
state. Images, settings, limits and required flags are fixed in this module;
timing is diagnostic and never decides acceptance.

Comparison partner. The worker warps each stage's
reference template with Keys' cubic kernel (a = -0.75) in float64 at
positions that are not rounded, while the product's CPU uses the same kernel
through cv2.warpAffine, which rounds the positions to 1/32 px and sums in
float32. The partner is the product's CPU with
progressive_dic.warped_reference_template replaced by
keys_template_warp.KeysTemplateWarp, which makes the worker's templates bit
for bit, so the rounding does not use up the tolerances and a broken
environment still shows. partner_template_warp() is the only place that
chooses it (PARTNER_TEMPLATE_WARP names the choice in every report). Once the
product's CPU itself warps that way, it returns
TemplateWarpCounter(progressive_dic.warped_reference_template) and the
partner is the product's CPU, still counted.

Scene (SCENE): an analytic speckle of Gaussian grains, evaluated exactly at
each pixel's material position and rounded to 8 bits (no periodic pattern).
The region of interest lies in the top-left corner of the image: its first
column and row of points, 16 px from the edge, have a first stage whose
search window leaves the image (the carry-over procedure solves them) or,
once the motion has carried them 10 px inwards, whose warped template
leaves it (the stage matches the plain template). Frame by frame the
material turns and shrinks about the region's centre and drifts, so a start
carries gradients that warp the templates. One frame (jump_frame) only
translates, by jump_shift_px more than the frame before, so every chain
stops at 33 px (its next stage would leave the 10 px capture range) and is
refined there. Four squares of one value (the reference's normalization
offset, so they become exactly zero, as in gpu_selfcheck's P07-P10) make the
point at each centre keep 33, 29, 25 or 21 px; their target templates are
flat, so a parabola or Gaussian search from a start fails there and the
chain runs. The quadratic cases add a curved displacement field.

Variants: IC-GN cases run the default settings, and IC-GN rejected
everywhere (icgn_reject_zncc 1) with icgn_fallback "parabola" (the chain's
value is kept, kind 6) and "nan" (every point stays missing; first two
frames only, VARIANT_FRAMES). Parabola and Gaussian run the default
settings only.

Before the inputs were fixed, they were checked on the CPU with the
partner's templates: every path that case_flags() counts on the partner was
exercised, and perturbing every non-constant correlation surface by up to
1e-4 and every IC-GN start and result by up to 1e-3 px changed no kept size,
diagnostic, carry-over count, carry-over age or point validity.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import sys
import threading
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.core import gpu_execution as ge  # noqa: E402
from scripts.gpu_qualification.extension_contract import (  # noqa: E402
    EXTENSION_LIMITS, REQUIRED_FLAGS,
)

CASE_IDS = tuple(ge._QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES)
PREFIX = ge._PROGRESSIVE_CARRYOVER_PREFIX
# The partner's template warp (partner_template_warp) and the worker's
# (the execution record's progressive.template_source).
PARTNER_TEMPLATE_WARP = "keys-f64-substitute-v1"
WORKER_TEMPLATE_SOURCE = "cuda-keys-f64"
FIXTURES = {"affine": "progressive-carryover-v1",
            "quadratic": "progressive-carryover-quadratic-v1"}
TARGET_SUBSET = 17
SEARCH_RANGE = 10
GRID_STEP = 20
PROGRESSIVE = {"enabled": True, "start_subset_size": 33, "subset_step": 4,
               "refine_search_radii": [4, 8, 10]}
SUBSET_SEQUENCE = [33, 29, 25, 21, 17]
# The scene (see the module text). Lengths in px of the 160 px image, angles
# in degrees; "centre" is the centre of turn and shrink, "step_*" the change
# of each frame except "jump_frame", which only adds "jump_shift_px".
# "quadratic_step" holds the second derivatives (d2u/dx2, d2u/dxdy, d2u/dy2,
# d2v/dx2, d2v/dxdy, d2v/dy2; 1/px) added per such frame about "centre" in
# the quadratic cases. "flat_squares" holds (x, y, side) of each square
# centred on a grid point; the grid step keeps every other grid point outside
# the squares (a target template mostly inside one leaves the quadratic IC-GN
# too little texture, and its acceptance then turns on chance).
SCENE = {
    "size": 160, "roi": [8, 8, 104, 104], "seed": 20261113,
    "grain_sigma_px": 1.5, "grain_cover": 0.5, "levels": [20.0, 215.0],
    "frames": 6, "centre": [60.0, 60.0],
    "step_rotation_deg": 2.0, "step_compression": 0.01, "step_shift_px": [1.5, 1.0],
    "jump_frame": 4, "jump_shift_px": [8.0, 0.0],
    "quadratic_step": [1.0e-4, -0.5e-4, 0.8e-4, -0.7e-4, 0.9e-4, -0.4e-4],
    "flat_squares": [[36, 36, 29], [76, 36, 25], [36, 76, 21], [76, 76, 17]],
}
ICGN_VARIANTS = ("standard", "reject-parabola", "reject-nan")
PEAK_VARIANTS = ("standard",)
VARIANT_SETTINGS = {
    "standard": {"icgn_fallback": "nan", "icgn_reject_zncc": 0.5},
    "reject-parabola": {"icgn_fallback": "parabola", "icgn_reject_zncc": 1.0},
    "reject-nan": {"icgn_fallback": "nan", "icgn_reject_zncc": 1.0},
}
# Frames each variant analyses (the first ones of the scene). With every
# point missing no point ever has a start, so the chain searches around the
# grid point; from the third frame the motion leaves that 10 px range and the
# stage peaks become chance maxima of the speckle (a decision no tolerance
# covers), so "reject-nan" stops after two frames.
VARIANT_FRAMES = {"standard": 6, "reject-parabola": 6, "reject-nan": 2}
# The limits of the reference-mode cases (extension_contract) and the 99th
# percentile of the progressive cases (gpu_selfcheck): px for displacement,
# positions and p99, dimensionless otherwise.
LIMITS = {"icgn": {**EXTENSION_LIMITS["icgn"], "p99_displacement_px": 1.5e-2},
          "zncc": {**EXTENSION_LIMITS["zncc"], "p99_displacement_px": 1.0e-3}}
# Every variant: CPU/GPU agreement (the discrete outcomes exactly) and CUDA.
AGREEMENT_FLAGS = (*REQUIRED_FLAGS, "selected_subset_sizes_equal", "diagnostics_equal",
                   "carryover_counts_equal", "cuda_stages_proven")
# Counted on the partner (the product's CPU route, point by point) ...
POINT_COUNT_KEYS = ("first_frame_chain_points", "start_search_points",
                    "search_failed_chain_points", "first_stage_carryover_points",
                    "nontarget_icgn_points", "kind6_points", "rejected_nan_points")
# ... from the partner's template warp, and from the worker's records.
COUNT_KEYS = (*POINT_COUNT_KEYS, "partner_warped_templates", "partner_plain_after_warp",
              "gpu_warped_stage_points", "gpu_warp_outside_points", "gpu_warp_kernel_points")
SESSION_ORDER_KEYS = ("icgn_session_creation_order", "intermediate_subset_sizes",
                      "larger_session_launches_after_smaller_creation")
PEAK_CASE_FLAGS = ("first_frame_chain_exercised", "start_search_exercised",
                   "search_failed_chain_exercised")
ICGN_CASE_FLAGS = ("first_frame_chain_exercised", "warped_chain_exercised",
                   "warp_outside_plain_exercised", "first_stage_carryover_exercised",
                   "nontarget_icgn_exercised", "fallback_kind6_exercised",
                   "rejected_nan_exercised", "cuda_warp_proven", "icgn_session_order_exercised")


# --------------------------------------------------------------------------
# Contract (also read by record_product_qualification.py)
# --------------------------------------------------------------------------

def solver(case_id):
    """(subpixel method, IC-GN interpolation, shape function) of a case."""
    method = ge._QUALIFICATION_CASE_CAPABILITY[case_id].removeprefix(PREFIX)
    shape = "quadratic" if method.startswith("quadratic:") else "affine"
    method = method.removeprefix("quadratic:")
    subpixel = method.split(":")[0]
    return subpixel, method.split(":")[-1] if subpixel == "icgn" else "bspline5", shape


def case_spec(case_id):
    """The fixed conditions a report states (JSON types: lists, not tuples)."""
    if case_id not in CASE_IDS:
        raise ValueError(f"unknown progressive carry-over case: {case_id}")
    subpixel, interpolation, shape = solver(case_id)
    variants = ICGN_VARIANTS if subpixel == "icgn" else PEAK_VARIANTS
    scene = {key: (list(value) if isinstance(value, (list, tuple)) else value)
             for key, value in SCENE.items()}
    scene["flat_squares"] = [list(square) for square in SCENE["flat_squares"]]
    if shape != "quadratic":
        scene.pop("quadratic_step")
    return {"fixture": FIXTURES[shape], "capability": ge._QUALIFICATION_CASE_CAPABILITY[case_id],
            "dtype": "uint8", "subset": TARGET_SUBSET, "search": SEARCH_RANGE, "step": GRID_STEP,
            "subpixel": subpixel, "icgn_interp": interpolation, "icgn_shape": shape,
            "progressive": {key: (list(value) if isinstance(value, list) else value)
                            for key, value in PROGRESSIVE.items()},
            "variants": list(variants),
            "variant_frames": {name: VARIANT_FRAMES[name] for name in variants},
            "cpu_template_warp": PARTNER_TEMPLATE_WARP, "scene": scene}


def variant_frames(variant):
    """The number of frames a variant analyses (VARIANT_FRAMES; 0 for an unknown name)."""
    return int(VARIANT_FRAMES.get(variant, 0)) if isinstance(variant, str) else 0


def expected_frame_validity(case_id, variant):
    """Whether each frame has a finite displacement: none when IC-GN rejects every point."""
    return [variant != "reject-nan"] * variant_frames(variant)


def _number(value, maximum=math.inf):
    return (type(value) in (int, float) and math.isfinite(value) and 0 <= value <= maximum)


def frame_record_proves_cuda(record, case_id):
    """One image's execution record: the combined CUDA session of this case's solver."""
    if not isinstance(record, dict):
        return False
    subpixel, interpolation, shape = solver(case_id)
    progress = record.get("progressive")
    icgn = record.get("icgn")
    device = str(record.get("last_actual_device", ""))
    stages = progress.get("stages") if isinstance(progress, dict) else None
    return bool(
        device.startswith("cuda:") and "+" not in device
        and record.get("last_cpu_verified_subsets") == 0
        and record.get("selected_backend") == "cuda-fused"
        and record.get("image_edge_policy") == "one_sided"
        and _number(record.get("last_kernel_ms")) and record["last_kernel_ms"] > 0
        and record.get("last_subpixel_method") == subpixel
        and record.get("last_algorithm") in ("cupy-fused-shared", "cupy-fused-global")
        and (subpixel != "icgn" or (
            isinstance(icgn, dict) and icgn.get("interpolation") == interpolation
            and icgn.get("shape", "affine") == shape
            and str(icgn.get("actual_device", "")).startswith("cuda:")
            and "+" not in str(icgn.get("actual_device", ""))))
        and isinstance(progress, dict)
        and progress.get("numerical_device") == "cuda"
        and progress.get("row_status_semantics") == "progressive-carryover-v1"
        and progress.get("template_source") == WORKER_TEMPLATE_SOURCE
        and progress.get("config") == {"subset_sequence": SUBSET_SEQUENCE,
                                       "refine_search_radii": PROGRESSIVE["refine_search_radii"]}
        and isinstance(stages, list)
        and all(isinstance(stage, dict) and type(stage.get("accepted_count")) is int
                for stage in stages)
        and [stage.get("subset_size") for stage in stages] == SUBSET_SEQUENCE[:len(stages)]
    )


def variant_checks(case_id, variant):
    """Every check of one variant of a report, by name (all must hold)."""
    if not isinstance(variant, dict) or not isinstance(variant.get("metrics"), dict):
        return {"variant_shape": False}
    name, metrics = variant.get("name"), variant["metrics"]
    icgn = solver(case_id)[0] == "icgn"
    valid = expected_frame_validity(case_id, name)
    checks = {"variant_shape": name in case_spec(case_id)["variants"]
              and variant.get("icgn") is icgn}
    for flag in AGREEMENT_FLAGS:
        if flag != "nonempty_valid_results" or all(valid):
            checks[flag] = metrics.get(flag) is True
    frames = metrics.get("valid_frames")
    checks["valid_frames"] = (isinstance(frames, list) and all(type(v) is bool for v in frames)
                              and frames == valid)
    for key, limit in LIMITS["icgn" if icgn else "zncc"].items():
        checks[key] = _number(metrics.get(key), limit)
    for key in ("cpu_seconds", "gpu_seconds"):
        checks[key] = _number(metrics.get(key))
    checks["gpu_frames"] = (type(metrics.get("gpu_frames")) is int
                            and metrics["gpu_frames"] == variant_frames(name) > 0)
    checks["gpu_points"] = type(metrics.get("gpu_points")) is int and metrics["gpu_points"] > 0
    checks["counts"] = all(type(metrics.get(key)) is int and metrics[key] >= 0
                           for key in COUNT_KEYS)
    checks["provider_record"] = frame_record_proves_cuda(variant.get("provider_record"), case_id)
    return checks


def case_flags(case_id, variants):
    """The paths a case exercised, from its variants' counts: each in at least one variant.

    The point counts come from the partner (the product's CPU route); the
    discrete outcomes the GPU must reproduce exactly (AGREEMENT_FLAGS) tie
    them to the GPU run. A warped stage and a plain stage after a warped
    footprint left the image need both the worker's count and the partner's.
    """
    def count(variant, key):
        metrics = variant.get("metrics") if isinstance(variant, dict) else None
        value = metrics.get(key) if isinstance(metrics, dict) else None
        return value if type(value) is int and value >= 0 else 0

    def exercised(*keys):
        return any(all(count(variant, key) > 0 for key in keys) for variant in variants)

    flags = {"first_frame_chain_exercised": exercised("first_frame_chain_points")}
    if solver(case_id)[0] != "icgn":
        flags.update(start_search_exercised=exercised("start_search_points"),
                     search_failed_chain_exercised=exercised("search_failed_chain_points"))
        return flags
    from scripts.gpu_qualification.record_product_qualification import _session_order_evidence
    flags.update(
        warped_chain_exercised=exercised("gpu_warped_stage_points", "partner_warped_templates"),
        warp_outside_plain_exercised=exercised("gpu_warp_outside_points",
                                               "partner_plain_after_warp"),
        first_stage_carryover_exercised=exercised("first_stage_carryover_points"),
        nontarget_icgn_exercised=exercised("nontarget_icgn_points"),
        fallback_kind6_exercised=exercised("kind6_points"),
        rejected_nan_exercised=exercised("rejected_nan_points"),
        cuda_warp_proven=exercised("gpu_warp_kernel_points"),
        icgn_session_order_exercised=any(
            isinstance(variant, dict) and isinstance(variant.get("metrics"), dict)
            and _session_order_evidence(variant["metrics"], TARGET_SUBSET)
            for variant in variants))
    return flags


def report_passes(case_id, variants):
    """Recompute a report's pass flag from its variants (the recorder's check)."""
    return bool(isinstance(variants, list) and variants
                and all(all(variant_checks(case_id, variant).values()) for variant in variants)
                and all(case_flags(case_id, variants).values()))


# --------------------------------------------------------------------------
# Scene
# --------------------------------------------------------------------------

class _Speckle:
    """Gaussian grains of standard deviation ``sigma`` px, evaluated exactly in float64.

    Centres are uniform over the image and an 8 sigma margin, amplitudes
    U(0.5, 1), and the grains cover the area ``cover`` times (pi sigma^2
    each). A grain adds nothing beyond 8 sigma from its centre.
    """

    CUTOFF = 8.0

    def __init__(self, size, sigma, cover, seed):
        rng = np.random.default_rng(seed)
        self.margin = self.CUTOFF * float(sigma)
        span = size + 2.0 * self.margin
        count = int(round(cover * span * span / (math.pi * sigma * sigma)))
        self.x = rng.uniform(-self.margin, size + self.margin, count)
        self.y = rng.uniform(-self.margin, size + self.margin, count)
        self.a = rng.uniform(0.5, 1.0, count)
        self.inv2s2 = 1.0 / (2.0 * float(sigma) ** 2)

    def __call__(self, x, y):
        """Values at the positions ``x``, ``y`` (float64 arrays of one shape)."""
        px_all, py_all = np.ravel(x), np.ravel(y)
        out = np.zeros(px_all.size, dtype=np.float64)
        cut2 = self.margin * self.margin
        for start in range(0, px_all.size, 1024):
            px, py = px_all[start:start + 1024], py_all[start:start + 1024]
            near = ((self.x >= px.min() - self.margin) & (self.x <= px.max() + self.margin)
                    & (self.y >= py.min() - self.margin) & (self.y <= py.max() + self.margin))
            gx, gy, ga = self.x[near], self.y[near], self.a[near]
            r2 = (px[:, None] - gx[None, :]) ** 2 + (py[:, None] - gy[None, :]) ** 2
            value = np.exp(-r2 * self.inv2s2)
            value[r2 > cut2] = 0.0
            out[start:start + 1024] = value @ ga
        return out.reshape(np.shape(x))


def deformation(scene, k):
    """Turn (deg), shrink, shift (px) and quadratic scale of frame ``k`` (1-based, 0: reference)."""
    regular = sum(1 for index in range(1, k + 1) if index != scene["jump_frame"])
    shift = regular * np.asarray(scene["step_shift_px"], dtype=np.float64)
    if k >= scene["jump_frame"]:
        shift = shift + np.asarray(scene["jump_shift_px"], dtype=np.float64)
    return (regular * float(scene["step_rotation_deg"]), regular * float(scene["step_compression"]),
            shift, regular)


def displacement(scene, k, x, y):
    """u, v (px) at the material positions ``x``, ``y`` in frame ``k``.

    u = (A - I)(X - c) + shift + q(X - c) with A = (1 - shrink) R(turn) and,
    in a quadratic scene, q the curved field of ``quadratic_step`` times the
    quadratic scale.
    """
    turn, shrink, shift, scale = deformation(scene, k)
    t = math.radians(turn)
    a11, a12 = (1.0 - shrink) * math.cos(t) - 1.0, -(1.0 - shrink) * math.sin(t)
    a21, a22 = (1.0 - shrink) * math.sin(t), (1.0 - shrink) * math.cos(t) - 1.0
    dx, dy = x - scene["centre"][0], y - scene["centre"][1]
    u = a11 * dx + a12 * dy + shift[0]
    v = a21 * dx + a22 * dy + shift[1]
    if "quadratic_step" in scene:
        uxx, uxy, uyy, vxx, vxy, vyy = (scale * value for value in scene["quadratic_step"])
        u = u + 0.5 * uxx * dx * dx + uxy * dx * dy + 0.5 * uyy * dy * dy
        v = v + 0.5 * vxx * dx * dx + vxy * dx * dy + 0.5 * vyy * dy * dy
    return u, v


def material_positions(scene, k, x, y, iterations=60):
    """The material positions X with X + u(X) = (x, y): fixed-point iteration (float64)."""
    mx, my = np.array(x, dtype=np.float64), np.array(y, dtype=np.float64)
    for _ in range(iterations):
        u, v = displacement(scene, k, mx, my)
        mx, my = x - u, y - v
    return mx, my


def _inside_squares(scene, x, y):
    """Whether material positions lie in a flat square (pixel-aligned in the reference)."""
    inside = np.zeros(np.shape(x), dtype=bool)
    for cx, cy, side in scene["flat_squares"]:
        half = int(side) // 2 + 0.5
        inside |= (np.abs(x - cx) < half) & (np.abs(y - cy) < half)
    return inside


def _square_value(reference, inside, roi):
    """The value that the reference's normalization subtracts: the squares become zero.

    The product (dic_engine.compute_intensity_normalization) subtracts the
    rounded mean of the region of interest from an 8-bit image. A constant
    float32 template of another value has roundoff variance in OpenCV, which
    the GPU matcher refuses (fused_backend.validate_constant_template_statistics).
    """
    from src.core.dic_engine import INTENSITY_STAGE_AFTER_PREPROCESS, compute_intensity_normalization
    x, y, w, h = roi
    value = int(np.rint(reference[y:y + h, x:x + w][~inside[y:y + h, x:x + w]].mean()))
    for _ in range(8):
        reference[inside] = value
        norm = compute_intensity_normalization(
            reference.astype(np.float32), tuple(roi), integer_source=True, source_dtype="uint8",
            stage=INTENSITY_STAGE_AFTER_PREPROCESS)
        if norm.offset == value:
            return value
        value = int(norm.offset)
    raise AssertionError("the flat squares do not normalize to zero")


def build_scene(spec):
    """The uint8 reference and frames of a case (deterministic)."""
    scene = spec["scene"]
    size = int(scene["size"])
    speckle = _Speckle(size, float(scene["grain_sigma_px"]), float(scene["grain_cover"]),
                       int(scene["seed"]))
    yy, xx = np.indices((size, size), dtype=np.float64)
    base = speckle(xx, yy)
    low, span = (float(value) for value in scene["levels"])
    lo, hi = float(base.min()), float(base.max())

    def levels(values):
        return np.clip(np.rint(low + span * (values - lo) / (hi - lo)), 0, 255).astype(np.uint8)

    reference = levels(base)
    value = _square_value(reference, _inside_squares(scene, xx, yy), scene["roi"])
    frames = []
    for k in range(1, int(scene["frames"]) + 1):
        mx, my = material_positions(scene, k, xx, yy)
        frame = levels(speckle(mx, my))
        frame[_inside_squares(scene, mx, my)] = value
        frames.append(frame)
    return reference, frames


def parameters(spec, variant, mode):
    """The product settings of a variant; ``mode`` is the GPU execution mode."""
    from src.core.dic_engine import DICParameters
    return DICParameters(
        method="TplMatch", n_workers=1, subset_size=int(spec["subset"]),
        search_range=int(spec["search"]), step_size=int(spec["step"]),
        subpixel_method=spec["subpixel"], icgn_interp=spec["icgn_interp"],
        icgn_shape=spec["icgn_shape"], fixed_reference_carryover=True,
        **VARIANT_SETTINGS[variant],
        extra={"gpu_execution": {"schema_version": 1, "mode": mode, "numerical_mode": "fast",
                                 "fused_threads": 512},
               "progressive_subset": dict(spec["progressive"])})


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------

def partner_template_warp():
    """The comparison partner's template warp (the only place it is chosen).

    While the product's CPU warps through cv2.warpAffine (positions rounded
    to 1/32 px, float32 sums), the GPU's float64 Keys templates (bit for
    bit, counted). When the product's CPU itself warps that way, return
    TemplateWarpCounter(progressive_dic.warped_reference_template) and set
    PARTNER_TEMPLATE_WARP to a new name.
    """
    from scripts.gpu_qualification.keys_template_warp import KeysTemplateWarp
    return KeysTemplateWarp()


class _ChainPoints:
    """Counts the partner's points by the path that solved them (POINT_COUNT_KEYS)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._context = None
        self.frame = -1
        self.counts = dict.fromkeys(POINT_COUNT_KEYS, 0)

    def observe(self, i, context, row, outcome):
        from src.core import dic_engine as de
        with self._lock:
            if context is not self._context:
                self._context, self.frame = context, self.frame + 1
            accepted = bool(row[1])
            kind = int(row[10]) if accepted else de.CARRY_FAILED
            start = int(context["init_source"][i]) != 0
            icgn = context["spm"] == "icgn"
            chain = outcome is not None
            counts = self.counts
            if (self.frame == 0 and chain and accepted
                    and kind in (de.CARRY_FROM_PROGRESSIVE, de.CARRY_PROGRESSIVE_FALLBACK_FIT)):
                counts["first_frame_chain_points"] += 1
            if not icgn:
                counts["start_search_points"] += int(start and not chain and accepted
                                                     and kind == de.CARRY_PEAK_FIT)
                counts["search_failed_chain_points"] += int(start and chain)
                return
            if not chain:
                return
            size = outcome.match.selected_subset_size
            counts["first_stage_carryover_points"] += int(
                size is None and accepted
                and kind in (de.CARRY_FROM_START, de.CARRY_FROM_SEARCH, de.CARRY_FALLBACK_FIT))
            counts["nontarget_icgn_points"] += int(
                outcome.icgn_attempted and int(size) != int(context["ss"]))
            counts["kind6_points"] += int(outcome.retained)
            counts["rejected_nan_points"] += int(
                outcome.icgn_attempted and not outcome.icgn_accepted and not outcome.retained)


@contextmanager
def record_chain_points():
    """Inside the block, count the points of the product's CPU combined route (_ChainPoints)."""
    from src.core import dic_engine
    recorder = _ChainPoints()
    original = dic_engine._match_progressive_carryover_point

    def point(i, context):
        row, outcome = original(i, context)
        recorder.observe(i, context, row, outcome)
        return row, outcome

    dic_engine._match_progressive_carryover_point = point
    try:
        yield recorder
    finally:
        dic_engine._match_progressive_carryover_point = original


@dataclass
class Run:
    outcome: object
    states: list
    carry: list
    records: list
    seconds: float
    warp: dict | None = None
    points: dict | None = None


def run_variant(case_id, variant, mode, *, scene=None):
    """Run a variant: "cpu" (the partner), "required" (the product's GPU route) or
    "accelerated" (the GPU worker without a qualification record, for CUDA tests).

    Every image adds the engine's carry-over state (qualify_reference_modes
    _snapshot), its carry-over counts and, on the GPU, its execution record.
    """
    from scripts.gpu_qualification.qualify_reference_modes import _snapshot
    from scripts.gpu_qualification.keys_template_warp import substitute_template_warp
    from src.core.dic_engine import DICEngine
    spec = case_spec(case_id)
    reference, frames = scene if scene is not None else build_scene(spec)
    frames = list(frames)[:variant_frames(variant)]
    params = parameters(spec, variant, "cpu" if mode == "cpu" else "required")
    roi = tuple(spec["scene"]["roi"])
    states, carry, records = [], [], []

    def instrument(engine):
        original = engine.process_frame

        def process(*args, **kwargs):
            result = original(*args, **kwargs)
            states.append(_snapshot(engine))
            carry.append(dict(getattr(engine._backend, "last_carryover_diagnostics", None) or {}))
            if mode != "cpu":
                records.append(_jsonable(engine.execution_record))
            return result

        engine.process_frame = process
        return engine

    with ExitStack() as stack:
        warp = points = None
        if mode == "cpu":
            warp = stack.enter_context(substitute_template_warp(partner_template_warp()))
            points = stack.enter_context(record_chain_points())
        started = time.perf_counter()
        if mode == "accelerated":
            from src.gpu.provider import create_accelerated_engine
            engine = instrument(create_accelerated_engine(params, frame_count=len(frames),
                                                          timeout_s=300))
            try:
                engine.set_reference_image(reference, roi)
                results = [engine.process_frame(image) for image in frames]
            finally:
                engine.close()
            outcome = SimpleNamespace(results=results, execution_meta={
                "planned_backend": "gpu", "actual_backend": "gpu", "gpu_attempted": True,
                "cpu_fallback": False, "completed": True})
        else:
            outcome = ge.execute_frame_sequence(
                params, reference, roi, lambda: iter(frames), len(frames),
                engine_factory=lambda *a, **k: instrument(DICEngine(*a, **k)),
                gpu_engine_factory=lambda *a, **k: instrument(ge.create_gpu_engine(*a, **k)))
        seconds = time.perf_counter() - started
    return Run(outcome, states, carry, records, seconds,
               None if warp is None else warp.counts(),
               None if points is None else dict(points.counts))


def _p99_displacement(cpu_results, gpu_results):
    differences = []
    for left, right in zip(cpu_results, gpu_results):
        a = np.asarray(left.displacements, dtype=np.float64)
        b = np.asarray(right.displacements, dtype=np.float64)
        if a.shape != b.shape:
            return math.inf
        paired = np.isfinite(a) & np.isfinite(b)
        differences.append(np.abs(a[paired] - b[paired]))
    values = np.concatenate(differences) if differences else np.empty(0)
    return float(np.quantile(values, 0.99)) if values.size else 0.0


def _stages(record):
    progress = record.get("progressive") if isinstance(record, dict) else None
    stages = progress.get("stages") if isinstance(progress, dict) else None
    return [stage for stage in stages if isinstance(stage, dict)] if isinstance(stages, list) else []


def compare_runs(case_id, variant, cpu, gpu):
    """Metrics of one variant from the partner's run and the GPU's run."""
    from scripts.gpu_qualification.qualify_reference_modes import compare
    frames = variant_frames(variant)
    metrics = compare(cpu.outcome, gpu.outcome, cpu.states, gpu.states, gpu.records, frames,
                      half=TARGET_SUBSET // 2)
    pairs = list(zip(cpu.outcome.results, gpu.outcome.results))
    complete = len(pairs) == frames == len(cpu.carry) == len(gpu.carry)
    metrics["selected_subset_sizes_equal"] = complete and all(
        a.progressive_subset_size is not None and b.progressive_subset_size is not None
        and np.array_equal(a.progressive_subset_size, b.progressive_subset_size)
        for a, b in pairs)
    metrics["diagnostics_equal"] = complete and all(
        a.progressive_diagnostics is not None
        and a.progressive_diagnostics == b.progressive_diagnostics for a, b in pairs)
    metrics["carryover_counts_equal"] = complete and cpu.carry == gpu.carry
    metrics["p99_displacement_px"] = _p99_displacement(cpu.outcome.results, gpu.outcome.results)
    stages = [stage for record in gpu.records for stage in _stages(record)]
    metrics["cuda_stages_proven"] = bool(
        len(gpu.records) == frames
        and all(frame_record_proves_cuda(record, case_id) for record in gpu.records)
        and sum(int(stage.get("accepted_count", 0)) for stage in stages) > 0)
    for key, name in (("gpu_warped_stage_points", "warped_count"),
                      ("gpu_warp_outside_points", "warp_outside_count"),
                      ("gpu_warp_kernel_points", "warp_kernel_count")):
        metrics[key] = int(sum(int(stage.get(name, 0)) for stage in stages))
    last = gpu.records[-1].get("progressive", {}) if gpu.records else {}
    for key in SESSION_ORDER_KEYS:
        metrics[key] = last.get(key) if isinstance(last, dict) else None
    metrics.update(cpu.points or dict.fromkeys(POINT_COUNT_KEYS, 0))
    warp = cpu.warp or {}
    metrics["partner_warped_templates"] = int(warp.get("templates_returned", 0))
    metrics["partner_plain_after_warp"] = int(warp.get("none_returned", 0))
    metrics.update(cpu_seconds=cpu.seconds, gpu_seconds=gpu.seconds)
    return metrics


def _jsonable(value):
    """JSON values: lists for tuples and arrays, None for non-finite numbers."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _digest(array):
    data = np.ascontiguousarray(array)
    return hashlib.sha256(str(data.shape).encode() + data.dtype.str.encode()
                          + data.tobytes()).hexdigest()


def run_case(case_id, identity):
    spec = case_spec(case_id)
    scene = build_scene(spec)
    icgn = spec["subpixel"] == "icgn"
    variants, failures = [], []
    for name in spec["variants"]:
        digests = [_digest(scene[0]), *[_digest(frame) for frame in scene[1][:variant_frames(name)]]]
        try:
            cpu = run_variant(case_id, name, "cpu", scene=scene)
            gpu = run_variant(case_id, name, "required", scene=scene)
            measured = compare_runs(case_id, name, cpu, gpu)
            measured["source_unchanged"] = bool(
                ge._product_integration_hash(ROOT) == identity["product_integration_hash"]
                and ge._expected_runtime_identity(ROOT) == identity["worker_identity"])
            metrics, record = measured, (gpu.records[-1] if gpu.records else {})
        except Exception as exc:
            # Nothing measured counts: every agreement flag is false.
            metrics, record = {key: False for key in AGREEMENT_FLAGS}, {}
            failures.append(f"{name}: {type(exc).__name__}")
            traceback.print_exc()
        variant = {"name": name, "icgn": icgn, "metrics": _jsonable(metrics),
                   "provider_record": _jsonable(record), "input_sha256": digests}
        failed = [key for key, passed in variant_checks(case_id, variant).items() if not passed]
        if failed and not any(text.startswith(name + ":") for text in failures):
            failures.append(f"{name}: " + ", ".join(failed))
        variants.append(variant)
    flags = case_flags(case_id, variants)
    failures.extend(f"case: {key}" for key, value in flags.items() if not value)
    # The recorder recomputes this from the variants; failures name what failed.
    passed = report_passes(case_id, variants)
    if not passed and not failures:
        failures.append("comparison failed")
    return {"schema_version": 1, "case_id": case_id, "capability": spec["capability"],
            "case": spec, "created_at": datetime.now(timezone.utc).isoformat(), **identity,
            "passed": passed, "failures": [] if passed else failures,
            "flags": flags, "variants": variants,
            "metrics": {"cpu_seconds": sum(_seconds(v, "cpu_seconds") for v in variants),
                        "gpu_seconds": sum(_seconds(v, "gpu_seconds") for v in variants)}}


def _seconds(variant, key):
    value = variant["metrics"].get(key)
    return float(value) if _number(value) else 0.0


def main():
    from scripts.gpu_selfcheck import _matrix_directory, _matrix_identity, _matrix_write_report
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--qualification-session", required=True)
    parser.add_argument("--case", action="append", choices=CASE_IDS)
    args = parser.parse_args()
    directory = _matrix_directory(args.output_dir)
    identity = _matrix_identity(args.qualification_session)
    passed = True
    for case in args.case or CASE_IDS:
        report = run_case(case, identity)
        _matrix_write_report(directory, report)
        print(case, "PASS" if report["passed"] else "FAIL", report["failures"], flush=True)
        passed &= report["passed"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
