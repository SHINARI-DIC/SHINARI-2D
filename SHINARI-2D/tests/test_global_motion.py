"""Compare global motion compensation and adaptive reference on synthetic warps.

The prescribed fields combine horizontal stretch and translation. Tests check
final-frame median displacement, strain, and correlation at stated tolerances.
"""
import numpy as np
import cv2
import pytest

from src.core.dic_engine import DICEngine, DICParameters


def _speckle(h=240, w=440, seed=0):
    rng = np.random.default_rng(seed)
    a = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 1.0)
    return ((a - a.min()) / (a.max() - a.min()) * 255).astype(np.uint8)


def _warp(ref, exx, tx):
    H, W = ref.shape
    M = np.array([[1.0 + exx, 0.0, tx], [0.0, 1.0, 0.0]], dtype=np.float32)
    # Forward map x_new=(1+exx)*x+tx gives u=exx*x+tx; x points right.
    return cv2.warpAffine(ref, M, (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def _run(ref, gmc, roi, sr, frames):
    params = DICParameters(
        method="TplMatch", subset_size=31, step_size=15, search_range=sr,
        update_reference=False, displacement_smoothing_sigma=0.0,
        global_motion_comp=gmc,
    )
    eng = DICEngine(params)
    eng.set_reference_image(ref, roi=roi)
    last = None
    for (exx, tx) in frames:
        last = eng.process_frame(_warp(ref, exx, tx))
    return last


def test_gmc_tracks_large_translation_and_recovers_strain():
    """Check final medians for synthetic tx=90 px and exx=0.04, search radius 12 px."""
    ref = _speckle()
    roi = (40, 60, 120, 120)
    T = 30
    frames = [(0.04 * t / T, 3.0 * t) for t in range(1, T + 1)]  # final tx=90px

    res_gmc = _run(ref, True, roi, sr=12, frames=frames)
    med_exx = float(np.nanmedian(res_gmc.exx))
    med_corr = float(np.nanmedian(res_gmc.correlation))
    med_u = float(np.nanmedian(res_gmc.displacements[..., 0]))
    # Recovers the known strain while tracking with high correlation.
    assert abs(med_exx - 0.04) < 0.012, f"exx={med_exx}"
    assert med_corr > 0.85, f"corr={med_corr}"
    # The final median u exceeds 80 px with compensation enabled.
    assert med_u > 80.0, f"u={med_u}"


def test_uncompensated_synthetic_translation_has_low_final_median_correlation():
    """Check low final median correlation for the specified uncompensated sequence."""
    ref = _speckle()
    roi = (40, 60, 120, 120)
    T = 30
    frames = [(0.04 * t / T, 3.0 * t) for t in range(1, T + 1)]  # final tx=90px >> 12px
    res = _run(ref, False, roi, sr=12, frames=frames)
    med_corr = float(np.nanmedian(res.correlation))
    # The final-frame median correlation is below the specified threshold.
    assert med_corr < 0.5, f"corr={med_corr} (uncompensated sequence correlation must be below 0.5)"


def test_gmc_on_off_median_displacement_agrees_for_two_pixel_translation():
    """Compare final median u with and without compensation for a 2 px translation."""
    ref = _speckle()
    roi = (40, 60, 120, 120)
    frames = [(0.0, 2.0)]  # only a 2px translation (within the window)
    a = _run(ref, False, roi, sr=20, frames=frames)
    b = _run(ref, True, roi, sr=20, frames=frames)
    ua = float(np.nanmedian(a.displacements[..., 0]))
    ub = float(np.nanmedian(b.displacements[..., 0]))
    assert abs(ua - ub) < 0.5 and abs(ua - 2.0) < 0.5


def test_global_motion_comp_param_default_false():
    """Global motion compensation is disabled by default."""
    assert DICParameters().global_motion_comp is False


# ----------------------------------------------------------
# Adaptive reference update (adaptive_reference)
# ----------------------------------------------------------

def _warp_stretch(ref, exx):
    H, W = ref.shape
    M = np.array([[1.0 + exx, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    return cv2.warpAffine(ref, M, (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def _run_stretch(ref, adaptive, roi, exx_max=0.30, T=30, sr=80):
    params = DICParameters(
        method="TplMatch", subset_size=31, step_size=15, search_range=sr,
        update_reference=False, displacement_smoothing_sigma=0.0,
        adaptive_reference=adaptive,
        adaptive_update_threshold=0.8, adaptive_min_correlation=0.4,
    )
    eng = DICEngine(params)
    eng.set_reference_image(ref, roi=roi)
    last = None
    for t in range(1, T + 1):
        last = eng.process_frame(_warp_stretch(ref, exx_max * t / T))
    return last


def test_adaptive_maintains_correlation_under_large_strain():
    """Compare final median correlation and strain for a synthetic 30% stretch."""
    ref = _speckle()
    roi = (40, 60, 150, 130)
    fixed = _run_stretch(ref, False, roi)
    adap = _run_stretch(ref, True, roi)
    corr_fixed = float(np.nanmedian(fixed.correlation))
    corr_adap = float(np.nanmedian(adap.correlation))
    exx_adap = float(np.nanmedian(adap.exx))
    # Compare final median correlation for the two reference strategies.
    assert corr_adap > corr_fixed + 0.15, f"adap={corr_adap}, fixed={corr_fixed}"
    assert corr_adap > 0.8, f"adap corr={corr_adap}"
    # Compare engineering strain du/dx: final median error is below 0.03.
    assert abs(exx_adap - 0.30) < 0.03, f"exx={exx_adap}"


def test_adaptive_reference_param_default_false():
    p = DICParameters()
    assert p.adaptive_reference is False
    assert p.adaptive_update_threshold == 0.7
    assert p.adaptive_max_fail == 5
