"""Inputs and analysis steps for the carry-over and progressive tests.

``collect(case)`` runs one of ``BASELINE_CASES``: the incremental initial
guess alone (``carry/...``) or progressive subset reduction alone
(``prog/...``). tests/test_carryover_progressive_baseline.py compares their
outputs with the values recorded by 1.18.3 (commit 88d95854), when neither
path could be combined with the other. The images are generated here, without
other test helpers, so a change to those helpers cannot move the recorded
values. Do not change the generators or cases used by ``BASELINE_CASES``.

``collect(case, PEAK_COMBINED_CASES)`` runs the two together with the
parabola or Gaussian peak fit (``comb/...``), whose order 1.23.0 kept;
tests/test_progressive_carryover_peak_baseline.py compares them with the
values recorded by 1.22.1 (commit bf4ab04a). Do not change those generators
or cases either.

The other generators serve tests/test_progressive_carryover.py and
tests/test_progressive_chain_first.py.
"""
from __future__ import annotations

import hashlib
import json

import cv2
import numpy as np

from src.core.dic_engine import DICEngine, DICParameters

BASE_COMMIT = "88d9585419881e7439afb3aa0e48396dce14ef50"
BASE_VERSION = "1.18.3"
BASELINE_NAME = "carryover_progressive_1183_baseline.json"
RESULT_FIELDS = ("displacements", "correlation", "exx", "eyy", "exy",
                 "grid_x", "grid_y", "inplane_jacobian")
OPTIONAL_FIELDS = ("affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy",
                   "progressive_subset_size")
CARRY_STATE = ("_carry_warp", "_carry_score", "_carry_age")
ANALYTIC_SIZE = 200
PROGRESSIVE_DEFAULT = {"enabled": True, "start_subset_size": 33,
                       "subset_step": 4, "refine_search_radii": [4, 8, 12]}


def array_identity(value):
    """Return dtype, shape and SHA-256 of the bytes and of the NaN mask."""
    array = np.asarray(value)
    return {
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
        "nan_mask_sha256": hashlib.sha256(np.isnan(array).tobytes(order="C")).hexdigest(),
    }


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def record_identity(value):
    """Return a JSON value and the SHA-256 of its sorted, compact form."""
    plain = _plain(value)
    text = json.dumps(plain, sort_keys=True, separators=(",", ":"))
    return {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "value": plain}


# ---------------------------------------------------------------------------
# Image generators
# ---------------------------------------------------------------------------
def analytic_texture(seed):
    """Sixty cosine waves: frequencies, phases and amplitudes."""
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi, 60)
    radius = rng.uniform(.03, .16, 60)
    frequency = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    return frequency, rng.uniform(0, 2 * np.pi, 60), rng.uniform(.4, 1., 60)


def motion(rotation_deg=0.0, stretch=(1.0, 1.0), shift=(0.0, 0.0)):
    """Material point X appears at c + A (X - c) + shift (c: image centre)."""
    t = np.radians(rotation_deg)
    rotation = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return rotation @ np.diag(stretch), np.asarray(shift, dtype=np.float64)


def analytic_image(texture, mapping, size=ANALYTIC_SIZE):
    """float32 image of the analytic texture moved by ``mapping``."""
    frequency, phase, amplitude = texture
    a, shift = mapping
    inverse = np.linalg.inv(a)
    yy, xx = np.indices((size, size), dtype=np.float64)
    c = (size - 1) / 2.0
    px, py = xx - c - shift[0], yy - c - shift[1]
    x = inverse[0, 0] * px + inverse[0, 1] * py + c
    y = inverse[1, 0] * px + inverse[1, 1] * py + c
    value = np.full(xx.shape, 100.0)
    for f, ph, amp in zip(frequency, phase, amplitude):
        value += 12 * amp * np.cos(2 * np.pi * (x * f[0] + y * f[1]) + ph)
    return value.astype(np.float32)


def analytic_truth(points, mapping, size=ANALYTIC_SIZE):
    """Exact displacement (px) of reference points under ``mapping``."""
    a, shift = mapping
    c = (size - 1) / 2.0
    return (points - c) @ a.T + c + shift - points


def speckle(height=128, width=128, seed=4):
    """uint8 blurred random impulses."""
    rng = np.random.default_rng(seed)
    impulses = np.zeros((height, width), dtype=np.float32)
    count = height * width // 12
    impulses[
        rng.integers(0, height, count),
        rng.integers(0, width, count),
    ] = rng.uniform(80.0, 255.0, count)
    blurred = cv2.GaussianBlur(impulses, (0, 0), 1.1)
    scaled = 15.0 + 235.0 * blurred / max(float(blurred.max()), 1.0)
    return np.clip(scaled, 0, 255).astype(np.uint8)


def translate(image, dx, dy):
    """Bicubic translation with a black border."""
    matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0)


def smooth_speckle(size=240, seed=7):
    """float32 blurred Gaussian noise (the global-motion tracker follows it)."""
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.normal(size=(size, size)).astype(np.float32), (0, 0), 1.6)
    return (100 + 40 * base / base.std()).astype(np.float32)


def reflect_shift(base, dx, dy):
    """Bicubic translation with a reflected border."""
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(base, matrix, (base.shape[1], base.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def occlude(image, seed):
    """Replace a 41 px square near the centre with uncorrelated noise."""
    rng = np.random.default_rng(seed)
    out = image.copy()
    out[80:121, 80:121] = rng.uniform(60.0, 140.0, (41, 41)).astype(np.float32)
    return out


def periodic_image(shift, *, seed, period=8.0, amplitude=30.0, texture_scale=0.03,
                   noise=3.0, size=ANALYTIC_SIZE):
    """float32 lattice translated by ``shift`` (px), over a weak analytic texture.

    Neighbouring lattice cells differ only through the weak texture: a 13 px
    subset often picks a cell ``period`` px away, a 33 px subset does not.
    Each image adds its own Gaussian noise (std ``noise``, seeded).
    """
    frequency, phase, amp = analytic_texture(202611096)
    yy, xx = np.indices((size, size), dtype=np.float64)
    x, y = xx - shift[0], yy - shift[1]
    value = 100.0 + amplitude * np.cos(2 * np.pi * x / period) * np.cos(2 * np.pi * y / period)
    for f, ph, a in zip(frequency, phase, amp):
        value += texture_scale * 12 * a * np.cos(2 * np.pi * (x * f[0] + y * f[1]) + ph)
    value += np.random.default_rng(seed).normal(0.0, noise, value.shape)
    return value.astype(np.float32)


# ---------------------------------------------------------------------------
# Baseline cases (recorded by 1.18.3; do not change)
# ---------------------------------------------------------------------------
def _carry_params(subpixel, *, fallback="nan", search=6, gmc=False):
    return DICParameters(
        subset_size=21, step_size=14, search_range=search,
        fixed_reference_carryover=True, subpixel_method=subpixel,
        icgn_interp="bspline5", icgn_fallback=fallback, global_motion_comp=gmc,
        n_workers=1, extra={"intensity_mode": "native"})


def _progressive_params(subpixel, *, step=9):
    return DICParameters(
        subset_size=15, step_size=step, search_range=15,
        subpixel_method=subpixel, icgn_interp="bspline5", n_workers=1,
        extra={"intensity_mode": "native", "progressive_subset": dict(PROGRESSIVE_DEFAULT)})


def _carry_rotation(fallback):
    texture = analytic_texture(202611091)
    frames = [analytic_image(texture, motion(rotation_deg=1.5 * k)) for k in range(1, 5)]
    return (_carry_params("icgn", fallback=fallback),
            analytic_image(texture, motion()), (55, 55, 91, 91), frames)


def _carry_translation(subpixel):
    texture = analytic_texture(202611092)
    frames = [analytic_image(texture, motion(shift=(1.3 * k, .45 * k))) for k in range(1, 5)]
    return (_carry_params(subpixel, search=3),
            analytic_image(texture, motion()), (40, 60, 70, 70), frames)


def _carry_occluded(subpixel, fallback):
    # The third image hides the centre: starts fail or lose correlation, are
    # searched again, fall back or stay missing, and restart from neighbours.
    texture = analytic_texture(202611093)
    frames = [analytic_image(texture, motion(rotation_deg=1.5 * k, shift=(.4 * k, -.2 * k)))
              for k in range(1, 6)]
    frames[2] = occlude(frames[2], 202611094)
    search = 6 if subpixel == "icgn" else 3
    return (_carry_params(subpixel, fallback=fallback, search=search),
            analytic_image(texture, motion()), (55, 55, 91, 91), frames)


def _carry_edge():
    # No ROI: the outer points rotate out of the image and their searches clip.
    texture = analytic_texture(202611095)
    frames = [analytic_image(texture, motion(rotation_deg=2.0 * k)) for k in range(1, 4)]
    params = _carry_params("icgn", search=6)
    params.step_size = 30
    return params, analytic_image(texture, motion()), None, frames


def _carry_global_motion():
    base = smooth_speckle()
    frames = [reflect_shift(base, 14 + .8 * k, -5 - .3 * k) for k in range(3)]
    return _carry_params("icgn", gmc=True), base, (70, 80, 90, 80), frames


def _progressive_translation(subpixel):
    reference = speckle(160, 160, seed=58)
    frames = [translate(reference, 4.3, -2.2), translate(reference, 1.7, 0.6)]
    return _progressive_params(subpixel), reference, None, frames


def _progressive_edge():
    reference = speckle(96, 96, seed=44)
    return _progressive_params("icgn", step=15), reference, None, [translate(reference, 3.0, 2.0)]


def _progressive_capture(subpixel):
    # 12.6 px: the second stage's radius-4 window leaves the 15 px capture
    # range, so points keep the 33 px result.
    reference = speckle(160, 160, seed=59)
    frames = [translate(reference, 12.6, -3.3), translate(reference, 6.2, 1.4)]
    return _progressive_params(subpixel), reference, (40, 40, 80, 80), frames


BASELINE_CASES = {
    "carry/icgn": lambda: _carry_rotation("nan"),
    "carry/icgn_pf": lambda: _carry_rotation("parabola"),
    "carry/parabola": lambda: _carry_translation("parabola"),
    "carry/gaussian": lambda: _carry_translation("gaussian"),
    "carry/icgn_gmc": _carry_global_motion,
    "carry/icgn_occluded": lambda: _carry_occluded("icgn", "nan"),
    "carry/icgn_pf_occluded": lambda: _carry_occluded("icgn", "parabola"),
    "carry/parabola_occluded": lambda: _carry_occluded("parabola", "nan"),
    "carry/icgn_edge": _carry_edge,
    "prog/icgn": lambda: _progressive_translation("icgn"),
    "prog/parabola": lambda: _progressive_translation("parabola"),
    "prog/gaussian": lambda: _progressive_translation("gaussian"),
    "prog/edge_icgn": _progressive_edge,
    "prog/capture_icgn": lambda: _progressive_capture("icgn"),
    "prog/capture_parabola": lambda: _progressive_capture("parabola"),
}


# ---------------------------------------------------------------------------
# Combined cases with the peak fit (recorded by 1.22.1; do not change)
# ---------------------------------------------------------------------------
PEAK_BASE_COMMIT = "bf4ab04a92122fe0cc953e31d394d74a73bdf19b"
PEAK_BASE_VERSION = "1.22.1"
PEAK_BASELINE_NAME = "carryover_progressive_peak_1221_baseline.json"


def _combined_params(subpixel, *, search=3, radii=(2, 3), subset=21, step=14):
    return DICParameters(
        subset_size=subset, step_size=step, search_range=search,
        fixed_reference_carryover=True, subpixel_method=subpixel,
        icgn_interp="bspline5", icgn_fallback="nan", n_workers=1,
        extra={"intensity_mode": "native", "progressive_subset": {
            "enabled": True, "start_subset_size": 33, "subset_step": 4,
            "refine_search_radii": list(radii)}})


def _combined_translation(subpixel):
    # Every later search succeeds, so only the first image runs the chain.
    texture = analytic_texture(202611073)
    frames = [analytic_image(texture, motion(shift=(1.3 * k, .45 * k))) for k in range(1, 6)]
    return (_combined_params(subpixel), analytic_image(texture, motion()),
            (40, 60, 70, 70), frames)


def _combined_occluded(subpixel):
    # The third image hides the centre: searches there fail and run the chain.
    texture = analytic_texture(202611093)
    frames = [analytic_image(texture, motion(rotation_deg=1.5 * k, shift=(.4 * k, -.2 * k)))
              for k in range(1, 6)]
    frames[2] = occlude(frames[2], 202611094)
    return (_combined_params(subpixel), analytic_image(texture, motion()),
            (55, 55, 91, 91), frames)


def _combined_capture(subpixel):
    # 12.6 px in the first image: points keep the 33 px result and carry it on.
    reference = speckle(160, 160, seed=59)
    frames = [translate(reference, *shift)
              for shift in ((12.6, -3.3), (13.4, -2.9), (14.1, -2.6))]
    return (_combined_params(subpixel, search=15, radii=(4, 8, 12), subset=15, step=9),
            reference, (40, 40, 80, 80), frames)


def _combined_edge(subpixel):
    # No ROI: the first stage of the outer points leaves the image.
    texture = analytic_texture(202611071)
    frames = [analytic_image(texture, motion(rotation_deg=1.5 * k, shift=(.6 * k, -.4 * k)))
              for k in range(1, 4)]
    return (_combined_params(subpixel, search=6, radii=(2, 4, 6), step=30),
            analytic_image(texture, motion()), None, frames)


PEAK_COMBINED_CASES = {
    "comb/parabola": lambda: _combined_translation("parabola"),
    "comb/gaussian": lambda: _combined_translation("gaussian"),
    "comb/parabola_occluded": lambda: _combined_occluded("parabola"),
    "comb/gaussian_occluded": lambda: _combined_occluded("gaussian"),
    "comb/parabola_capture": lambda: _combined_capture("parabola"),
    "comb/parabola_edge": lambda: _combined_edge("parabola"),
}


def collect(case, cases=None):
    """Return ``(arrays, records)`` of one case, keyed ``case|frame|name``.

    ``cases`` is ``BASELINE_CASES`` (the default) or ``PEAK_COMBINED_CASES``.
    """
    params, reference, roi, frames = (BASELINE_CASES if cases is None else cases)[case]()
    arrays, records = {}, {}
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, roi)
        backend = engine._backend
        for index, frame in enumerate(frames):
            result = engine.process_frame(frame)
            prefix = f"{case}|{index}|"
            for name in RESULT_FIELDS:
                arrays[prefix + name] = getattr(result, name)
            for name in OPTIONAL_FIELDS:
                value = getattr(result, name)
                if value is not None:
                    arrays[prefix + name] = value
            records[prefix + "backend"] = result.backend
            records[prefix + "progressive_diagnostics"] = result.progressive_diagnostics
            if params.fixed_reference_carryover:
                for name in CARRY_STATE:
                    arrays[prefix + name] = getattr(backend, name)
                records[prefix + "carryover_diagnostics"] = backend.last_carryover_diagnostics
        records[f"{case}|execution_record"] = engine.execution_record
    finally:
        engine.close()
    return arrays, records
