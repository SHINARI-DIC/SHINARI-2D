"""Check cumulative displacement with sequential reference-image updates.

The synthetic translation cases compare horizontal displacement against the
original reference grid, using integer and subpixel increments. Assertions
use the mean over interior grid points and explicit pixel tolerances.
"""
from __future__ import annotations
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import cv2
import pytest
from src.core.dic_engine import DICEngine, DICParameters

W, H = 360, 240
ROI = (40, 40, W - 80, H - 80)


def _speckle(seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W), np.float64)
    n = W * H // 25
    img[rng.integers(0, H, n), rng.integers(0, W, n)] = 255.0
    return (cv2.GaussianBlur(img, (0, 0), 2.0) / img.max() * 255).astype(np.uint8)


def _translate(ref, tx):
    M = np.float32([[1, 0, tx], [0, 1, 0]])
    return cv2.warpAffine(ref, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


@pytest.mark.parametrize("n_workers", [1, 0])
def test_update_reference_reports_cumulative_displacement(n_workers):
    """Check interior mean displacement for translations of 2 through 12 px."""
    ref = _speckle()
    frames = [_translate(ref, 2.0 * k) for k in range(1, 7)]
    p = DICParameters(method="TplMatch", subset_size=21, step_size=20, search_range=20,
                      update_reference=True, subpixel_method="icgn", n_workers=n_workers)
    e = DICEngine(p)
    e.set_reference_image(ref, roi=ROI)
    try:
        means = []
        for f in frames:
            r = e.process_frame(f)
            means.append(float(np.nanmean(r.u[1:-1, 1:-1])))
    finally:
        e.close()
    expected = [2.0 * k for k in range(1, 7)]
    for got, exp in zip(means, expected):
        assert got == pytest.approx(exp, abs=0.4), f"Not cumulative: {means} vs {expected}"


def test_update_reference_matches_fixed_for_translation():
    """Compare updated and fixed references for the synthetic translation series."""
    ref = _speckle()
    frames = [_translate(ref, 2.0 * k) for k in range(1, 6)]

    def run(ur):
        p = DICParameters(method="TplMatch", subset_size=21, step_size=20,
                          search_range=20, update_reference=ur, subpixel_method="icgn", n_workers=1)
        e = DICEngine(p)
        e.set_reference_image(ref, roi=ROI)
        try:
            return [float(np.nanmean(e.process_frame(f).u[1:-1, 1:-1])) for f in frames]
        finally:
            e.close()
    u_fixed = run(False)
    u_updated = run(True)
    for a, b in zip(u_fixed, u_updated):
        assert a == pytest.approx(b, abs=0.4)


@pytest.mark.parametrize("n_workers", [1, 0])
def test_update_reference_accumulates_subpixel_per_frame(n_workers):
    """Check 0.25 px/frame translation over 16 frames with template matching.

    The final mean displacement is compared with 4.0 px using a 0.6 px
    tolerance; initial, middle, and final means must increase in that order.
    """
    ref = _speckle()
    per_frame = 0.25
    n = 16
    frames = [_translate(ref, per_frame * k) for k in range(1, n + 1)]
    p = DICParameters(method="TplMatch", subset_size=31, step_size=20,
                      search_range=20, update_reference=True, subpixel_method="icgn", n_workers=n_workers)
    e = DICEngine(p)
    e.set_reference_image(ref, roi=ROI)
    try:
        means = [float(np.nanmean(r.u[1:-1, 1:-1]))
                 for r in (e.process_frame(f) for f in frames)]
    finally:
        e.close()
    # The final displacement must exceed a single frame increment.
    assert means[-1] > 3.0, f"cumulative mean displacement is below the required 3.0 pixels: {means}"
    # Compare the final mean with the prescribed total translation in pixels.
    assert means[-1] == pytest.approx(per_frame * n, abs=0.6), means
    # Compare three samples; this does not test every successive increment.
    assert means[-1] > means[len(means) // 2] > means[0]
