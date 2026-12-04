"""Deterministic image pair with six deliberately stronger wrong integer peaks.

The floating-point image conversion is shared with gpu_selfcheck's matrix.
The false copies are test data, not a model of a physical displacement field.
"""

from __future__ import annotations

import numpy as np

from tests.native_input_support import make_blobs, render_translation


# Use a dense background (density_px2=8, sigma=1.5) to keep unrelated regions
# trackable while the six pasted copies exercise wrong-peak recovery.
# Noise amplitudes are fixed per point to construct this controlled case;
# they are test data, not fitted product acceptance thresholds.
WRONG_PEAK_NOISE_SIGMA = (0.245, 0.200, 0.215, 0.195, 0.240, 0.220)
WRONG_PEAK_ROI = (60, 60, 264, 264)
WRONG_PEAK_NOMINAL_CENTERS = (
    (96, 96), (192, 96), (288, 96),
    (96, 288), (192, 288), (288, 288),
)


def make_wrong_peak_pair(
    centers, *, rng_seed=20261015, shape=(384, 384), shift=(0.45, 0.37),
    paste_offset=(17, -9), noise_sigma=WRONG_PEAK_NOISE_SIGMA,
    dtype="float32",
):
    """Return reference, current and translation truth with noisy false copies.

    Pass no centres to obtain the reference for constructing the actual DIC
    grid, then pass the six chosen grid centres to create the same reference
    and the corrupted current image. float64 leaves conversion to selfcheck.
    noise_sigma is either one scalar for diagnostic sweeps or one fixed value
    per centre, in the supplied order. Empty centres create no false copies.
    """
    centers = tuple(centers)
    sigmas = np.asarray(noise_sigma, dtype=np.float64)
    if sigmas.ndim > 1 or not np.all(np.isfinite(sigmas)) or np.any(
        (sigmas < 0.10) | (sigmas > 0.25)
    ):
        raise ValueError("wrong-peak noise sigma must be finite and within 0.10 to 0.25")
    if sigmas.ndim == 0:
        sigmas = np.full(len(centers), float(sigmas))
    elif centers and sigmas.shape != (len(centers),):
        raise ValueError("wrong-peak noise sigma must have one value per centre")
    h, w = shape
    blobs = make_blobs(np.random.default_rng(rng_seed), w, h,
                       density_px2=8.0, sigma=1.5)
    reference = render_translation(blobs, w, h, 0.0, 0.0)
    current = render_translation(blobs, w, h, *shift)
    rng = np.random.default_rng(rng_seed + 1)
    dx, dy = paste_offset
    for (cx, cy), sigma in zip(centers, sigmas):
        cx, cy = int(cx), int(cy)
        block = reference[cy - 6:cy + 7, cx - 6:cx + 7]
        target = current[cy + dy - 6:cy + dy + 7,
                         cx + dx - 6:cx + dx + 7]
        if block.shape != (13, 13) or target.shape != (13, 13):
            raise ValueError("wrong-peak copies must fit inside both images")
        target[:] = block + rng.normal(
            0.0, sigma * block.std(), block.shape,
        )
    if np.dtype(dtype) == np.dtype("float32"):
        maximum = float(reference.max())
        reference = np.float32(2.6 + 0.4 * reference / maximum)
        current = np.float32(2.6 + 0.4 * current / maximum)
    elif np.dtype(dtype) != np.dtype("float64"):
        raise ValueError("wrong-peak images support only float32 or float64")
    return reference, current, tuple(shift)


def wrong_peak_centers(reference):
    """Choose the nearest actual reference-grid point for each nominal centre."""
    from src.core.dic_engine import DICEngine, DICParameters

    engine = DICEngine(DICParameters(
        method="TplMatch", subpixel_method="icgn", icgn_interp="bspline5",
        icgn_fallback="nan", icgn_seed_retry=True, subset_size=9,
        step_size=5, search_range=45, n_workers=1,
        extra={"intensity_mode": "native"},
    ))
    try:
        engine.set_reference_image(reference, WRONG_PEAK_ROI)
        grid = engine._backend._poi0
        return [tuple(int(v) for v in grid[np.argmin(
            np.sum((grid - np.asarray(nominal)) ** 2, axis=1)
        )]) for nominal in WRONG_PEAK_NOMINAL_CENTERS]
    finally:
        engine.close()


def wrong_peak_neighborhood_mask(grid_x, grid_y, centers, paste_offset=(17, -9)):
    """Mark corrupt-copy support (Chebyshev distance <= 13 from paste centres)."""
    mask = np.zeros(np.asarray(grid_x).shape, dtype=bool)
    dx, dy = paste_offset
    for cx, cy in centers:
        mask |= np.maximum(np.abs(grid_x - (cx + dx)),
                           np.abs(grid_y - (cy + dy))) <= 13
    return mask
