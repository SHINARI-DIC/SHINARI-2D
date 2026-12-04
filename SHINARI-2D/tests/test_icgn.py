"""Test inverse compositional Gauss-Newton (IC-GN) affine subset refinement.

IC-GN minimizes zero-mean normalized sum of squared differences (ZNSSD).
The image sampler is selected separately as third- or fifth-order B-spline interpolation.
Tests use generated speckle images to check parameter validation, specified
translation/strain tolerances, rejection policies, cache reuse, neighbor-seeded
retry, and selected arrays at one and eight workers. These cases do not establish
general accuracy or absence of races."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend


# ----------------------------------------------------------
# Synthetic speckle & deformation (same convention as test_dic_calibration)
# ----------------------------------------------------------

def make_speckle(size: int = 320, seed: int = 0, sigma: float = 2.0,
                 density: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float64)
    # density is the mean pixels per dot; sigma is the blur width in pixels.
    n_dots = int(size * size / density)
    xs = rng.integers(0, size, n_dots)
    ys = rng.integers(0, size, n_dots)
    img[ys, xs] = 255.0
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    img = (img - img.min()) / (img.max() - img.min()) * 220.0 + 20.0
    return img.astype(np.uint8)


def deform(ref: np.ndarray, exx=0.0, eyy=0.0, shear=0.0, tx=0.0, ty=0.0) -> np.ndarray:
    """Apply x/y stretch increments, x displacement gradient in y, and translation.

    exx/eyy set Mxx-1/Myy-1; shear sets Mxy. These are map parameters,
    not general finite-strain tensor components. tx/ty are in pixels.
    """
    h, w = ref.shape
    M = np.float32([[1.0 + exx, shear, tx], [0.0, 1.0 + eyy, ty]])
    return cv2.warpAffine(ref, M, (w, h), flags=cv2.INTER_CUBIC)


def _run(ref, defimg, subpixel="parabola", search_range=15, n_workers=1, **kw):
    p = DICParameters(
        method="TplMatch", subset_size=31, step_size=12, search_range=search_range,
        update_reference=False, n_workers=n_workers, subpixel_method=subpixel, **kw,
    )
    eng = DICEngine(p)
    try:
        eng.set_reference_image(ref, roi=(60, 60, ref.shape[1] - 120, ref.shape[0] - 120))
        return eng.process_frame(defimg)
    finally:
        eng.close()


# ----------------------------------------------------------
# 1. Parameter and interpolation checks
# ----------------------------------------------------------

def test_icgn_subpixel_method_accepted():
    p = DICParameters(subpixel_method="icgn")
    assert p.subpixel_method == "icgn"


def test_invalid_subpixel_method_rejected():
    with pytest.raises(ValueError):
        DICParameters(subpixel_method="bogus")


def test_invalid_icgn_interp_rejected():
    with pytest.raises(ValueError):
        DICParameters(subpixel_method="icgn", icgn_interp="bogus")


def test_invalid_icgn_fallback_rejected():
    with pytest.raises(ValueError):
        DICParameters(subpixel_method="icgn", icgn_fallback="bogus")


def test_icgn_defaults():
    p = DICParameters()
    assert p.icgn_interp == "bspline5"
    assert p.icgn_fallback == "nan"
    assert 0.0 < p.icgn_reject_zncc < 1.0
    assert p.icgn_max_iter >= 1


def test_bspline_interp_accepted():
    # Accept both B-spline sampler selections.
    for it in ("bspline3", "bspline5"):
        p = DICParameters(subpixel_method="icgn", icgn_interp=it)
        assert p.icgn_interp == it


def _fourier_shift_u8(img, du):
    """Generate a periodic horizontal Fourier shift, then clip and quantize to uint8."""
    from scipy.ndimage import fourier_shift
    f = np.fft.fft2(np.asarray(img, dtype=np.float64))
    return np.clip(np.fft.ifft2(fourier_shift(f, (0.0, du))).real, 0, 255).astype(np.uint8)


def _icgn_mean_gain(ref, interp, du=0.1):
    """Return mean finite horizontal displacement divided by imposed shift du."""
    d = _fourier_shift_u8(ref, du)
    p = DICParameters(method="TplMatch", subset_size=31, step_size=15, search_range=4,
                      update_reference=False, n_workers=1, subpixel_method="icgn",
                      icgn_interp=interp)
    eng = DICEngine(p)
    try:
        eng.set_reference_image(ref, roi=(50, 50, ref.shape[1] - 100, ref.shape[0] - 100))
        r = eng.process_frame(d)
    finally:
        eng.close()
    u = r.u[np.isfinite(r.u)]
    return float(np.mean(u)) / du


def test_bspline5_gain_within_seven_percent_for_point_one_pixel_shift():
    """Both B-spline mean-displacement gains lie within 7% for this 0.1 px shift."""
    ref = make_speckle(320, seed=3)
    for interp in ("bspline3", "bspline5"):
        gain = _icgn_mean_gain(ref, interp)
        assert 0.93 <= gain <= 1.07, f"{interp} gain out of range: {gain:.3f}"


def test_bspline_gain_within_three_percent_for_one_pixel_shift():
    """Both B-spline gains differ from one by less than 0.03 for this 1 px shift."""
    ref = make_speckle(320, seed=5)
    for interp in ("bspline3", "bspline5"):
        gain = _icgn_mean_gain(ref, interp, du=1.0)
        assert abs(gain - 1.0) < 0.03


def test_bspline_coefficients_interpolate_at_image_edges():
    """Reconstruct the generated image at integer grid points, including edges,
    with mirror boundaries; maximum intensity error must be below 1e-6."""
    from scipy.ndimage import map_coordinates
    ref = make_speckle(96, seed=7).astype(np.float64)
    for interp in ("bspline3", "bspline5"):
        coef = OpenCVBackend._icgn_prepare_frame(ref, interp)
        yy, xx = np.mgrid[0:ref.shape[0], 0:ref.shape[1]].astype(np.float64)
        rec = map_coordinates(coef, (yy, xx), order=int(interp[-1]),
                              mode="mirror", prefilter=False)
        err = float(np.abs(rec - ref).max())
        assert err < 1e-6, f"{interp}: reconstruction error at edge grid points {err:.3g}"


def test_bspline5_edge_roi_point_one_pixel_gain_within_ten_percent():
    """For a 0.1-pixel shift and ROI margin of 16 pixels, finite bspline5
    displacements have a mean gain between 0.90 and 1.10."""
    ref = make_speckle(320, seed=11)
    du = 0.1
    d = _fourier_shift_u8(ref, du)
    p = DICParameters(method="TplMatch", subset_size=31, step_size=15, search_range=4,
                      update_reference=False, n_workers=1, subpixel_method="icgn",
                      icgn_interp="bspline5")
    eng = DICEngine(p)
    try:
        eng.set_reference_image(ref, roi=(16, 16, ref.shape[1] - 32, ref.shape[0] - 32))
        r = eng.process_frame(d)
    finally:
        eng.close()
    u = r.u[np.isfinite(r.u)]
    assert u.size > 0
    gain = float(np.mean(u)) / du
    assert 0.90 <= gain <= 1.10, f"edge-ROI bspline5 gain: {gain:.3f}"


def test_bspline_nan_pixel_does_not_poison_coefficients():
    """A generated image with one NaN pixel produces finite bspline5 coefficients."""
    cur = make_speckle(200, seed=17).astype(np.float64)
    cur[3, 3] = np.nan
    coef = OpenCVBackend._icgn_prepare_frame(cur, "bspline5")
    assert np.all(np.isfinite(coef)), "NaN has propagated into the coefficient array"


def test_icgn_refine_rejects_nonfinite_g():
    """Refinement rejects a prepared coefficient subset whose central pixel is NaN."""
    ref = make_speckle(120, seed=19).astype(np.float64)
    pre = OpenCVBackend._icgn_precompute_at(ref, 45, 45, 31)
    cur = OpenCVBackend._icgn_prepare_frame(ref, "bspline5")
    cur[45, 45] = np.nan   # Contaminate the center of the subset footprint
    out = OpenCVBackend._icgn_refine(pre, cur, 45.0, 45.0,
                                     (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                                     20, 1e-3, "bspline5")
    assert out[7] is False, f"NaN-contaminated subset was not rejected: {out}"


# ----------------------------------------------------------
# 2. Kernel unit tests
# ----------------------------------------------------------

def test_icgn_kernel_flat_subset_is_singular():
    """A flat (zero-gradient) subset is singular -> precompute singular,
    refine ok=False."""
    flat = np.full((31, 31), 128.0, np.float32)
    precomp = OpenCVBackend._icgn_precompute_at(flat, 15, 15, 31)
    assert precomp[-1] is True  # singular flag
    curr = np.full((100, 100), 128.0, np.float32)
    out = OpenCVBackend._icgn_refine(precomp, curr, 50.0, 50.0,
                                     (0, 0, 0, 0, 0, 0))
    assert out[-1] is False  # ok=False (hard failure)


@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
def test_icgn_kernel_recovers_subpixel_translation(interp):
    """The kernel recovers a known subpixel translation of (0.37, -0.42) px."""
    img = make_speckle(160, seed=5, sigma=2.0).astype(np.float64)
    dx, dy = 0.37, -0.42
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted = cv2.warpAffine(img, M, (160, 160), flags=cv2.INTER_CUBIC).astype(np.float32)
    shifted = OpenCVBackend._icgn_prepare_frame(shifted, interp)
    cx = cy = 80
    half = 15
    precomp = OpenCVBackend._icgn_precompute_at(img, cx, cy, 2 * half + 1)
    assert precomp[-1] is False
    # The integer peak is at the center (|shift|<1px). Refine u,v starting
    # from p_init=0.
    u, v, ux, uy, vx, vy, zncc, ok = OpenCVBackend._icgn_refine(
        precomp, shifted, float(cx), float(cy), (0, 0, 0, 0, 0, 0),
        max_iter=30, conv_tol=1e-3, interp=interp,
    )
    assert ok
    assert zncc > 0.99
    assert u == pytest.approx(dx, abs=0.05)
    assert v == pytest.approx(dy, abs=0.05)


# ----------------------------------------------------------
# 3. Mean x strain for generated uniaxial stretches
# ----------------------------------------------------------

@pytest.mark.parametrize("exx_true", [0.01, 0.03])
def test_icgn_uniaxial_accuracy(exx_true):
    ref = make_speckle(seed=0)
    d = deform(ref, exx=exx_true)
    res = _run(ref, d, subpixel="icgn")
    interior = res.exx[1:-1, 1:-1]
    assert np.nanmean(interior) == pytest.approx(exx_true, abs=0.004)
    # Most points are valid (not rejected)
    assert np.mean(np.isfinite(res.u)) > 0.9


# ----------------------------------------------------------
# 4. Neighborhood-displacement deviations for clean and noisy stretches
# ----------------------------------------------------------

def _neighbor_incoherence(u, v):
    """Magnitude of the difference between each subset's displacement and its
    3x3 neighborhood median [px]."""
    import warnings
    from numpy.lib.stride_tricks import sliding_window_view
    devs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # An all-NaN neighborhood is expected
        for F in (u, v):
            P = np.pad(F, 1, mode="edge")
            Wd = sliding_window_view(P, (3, 3)).reshape(F.shape[0], F.shape[1], 9)
            devs.append(F - np.nanmedian(Wd, axis=2))
    return np.sqrt(devs[0] ** 2 + devs[1] ** 2)


def test_icgn_uniform_stretch_has_lower_median_neighbor_deviation():
    """For a generated uniform 12% x stretch, IC-GN has a lower median
    displacement deviation from the 3-by-3 neighborhood median than parabola."""
    ref = make_speckle(seed=2, sigma=2.5, density=60)  # Slightly sparse markers
    d = deform(ref, exx=0.12)                          # Large strain (subset distortion)
    rp = _run(ref, d, subpixel="parabola", search_range=30)
    ri = _run(ref, d, subpixel="icgn", search_range=30)
    inc_p = np.nanmedian(_neighbor_incoherence(rp.u, rp.v))
    inc_i = np.nanmedian(_neighbor_incoherence(ri.u, ri.v))
    assert inc_i < inc_p  # Lower median neighborhood-displacement deviation for this image pair.


def test_icgn_noisy_stretch_has_no_more_neighbor_deviations_above_five_pixels():
    """For the generated noisy 12% x stretch, IC-GN has no more displacement
    deviations above 5 pixels from the neighborhood median than parabola."""
    ref0 = make_speckle(seed=3, sigma=2.5, density=60)
    d0 = deform(ref0, exx=0.12)
    rng = np.random.default_rng(123)
    sn = 28.0
    ref = np.clip(ref0 + rng.normal(0, sn, ref0.shape), 0, 255).astype(np.uint8)
    d = np.clip(d0 + rng.normal(0, sn, d0.shape), 0, 255).astype(np.uint8)
    rp = _run(ref, d, subpixel="parabola", search_range=30)
    ri = _run(ref, d, subpixel="icgn", search_range=30)
    # Count finite displacement deviations above 5 px from the neighborhood median.
    inc_p = _neighbor_incoherence(rp.u, rp.v).ravel()
    inc_i = _neighbor_incoherence(ri.u, ri.v).ravel()
    fly_p = int(np.nansum(inc_p > 5.0))
    fly_i = int(np.nansum(inc_i > 5.0))
    # Compare counts for this generated noisy image pair.
    assert fly_i <= fly_p


# ----------------------------------------------------------
# 5. One-worker and eight-worker result comparison
# ----------------------------------------------------------

def test_icgn_parallel_matches_serial():
    """For this generated pair, one and eight workers give close u/v values
    on common finite-u points and identical finite-u masks."""
    ref = make_speckle(seed=7)
    d = deform(ref, exx=0.02, tx=1.5)
    r1 = _run(ref, d, subpixel="icgn", n_workers=1)
    r8 = _run(ref, d, subpixel="icgn", n_workers=8)
    m = np.isfinite(r1.u) & np.isfinite(r8.u)
    assert m.any()
    assert np.allclose(r1.u[m], r8.u[m], atol=1e-4)
    assert np.allclose(r1.v[m], r8.v[m], atol=1e-4)
    # The NaN pattern also matches
    assert np.array_equal(np.isfinite(r1.u), np.isfinite(r8.u))


# ----------------------------------------------------------
# 6. Fallback policy
# ----------------------------------------------------------

def test_icgn_parabola_fallback_matches_parabola_finite_masks():
    """For the generated noisy stretch, parabola fallback has the same finite
    u/v masks as parabola alone; displacement equality is not inspected."""
    ref0 = make_speckle(seed=9, sigma=2.0, density=70)
    d0 = deform(ref0, exx=0.10)
    rng = np.random.default_rng(321)
    ref = np.clip(ref0 + rng.normal(0, 25, ref0.shape), 0, 255).astype(np.uint8)
    d = np.clip(d0 + rng.normal(0, 25, d0.shape), 0, 255).astype(np.uint8)
    # Use a high reject threshold to force many rejections
    res = _run(ref, d, subpixel="icgn", search_range=25,
               icgn_reject_zncc=0.95, icgn_fallback="parabola")
    parabola_result = _run(ref, d, subpixel="parabola", search_range=25)
    # Compare finite displacement masks against the parabola-only result.
    assert np.array_equal(np.isfinite(res.u), np.isfinite(parabola_result.u))
    assert np.array_equal(np.isfinite(res.v), np.isfinite(parabola_result.v))
    assert np.any(np.isfinite(res.u))


def test_icgn_fallback_nan_rejects_with_high_threshold():
    """With fallback='nan' plus a high reject threshold, a rejected subset
    becomes NaN."""
    ref0 = make_speckle(seed=9, sigma=2.0, density=70)
    d0 = deform(ref0, exx=0.10)
    rng = np.random.default_rng(321)
    ref = np.clip(ref0 + rng.normal(0, 25, ref0.shape), 0, 255).astype(np.uint8)
    d = np.clip(d0 + rng.normal(0, 25, d0.shape), 0, 255).astype(np.uint8)
    res = _run(ref, d, subpixel="icgn", search_range=25,
               icgn_reject_zncc=0.95, icgn_fallback="nan")
    assert np.any(~np.isfinite(res.u))  # Some subsets are rejected (NaN)


# ----------------------------------------------------------
# 7. Cross-frame cache of reference precomputation (fixed reference) is
#    numerically identical
# ----------------------------------------------------------

def _multi_frame_results(ref, frames, clear_cache_each_frame: bool, **kw):
    p = DICParameters(
        method="TplMatch", subset_size=31, step_size=12, search_range=15,
        update_reference=False, n_workers=1, subpixel_method="icgn", **kw,
    )
    eng = DICEngine(p)
    try:
        eng.set_reference_image(ref, roi=(60, 60, ref.shape[1] - 120, ref.shape[0] - 120))
        out = []
        for f in frames:
            if clear_cache_each_frame:
                eng._backend._icgn_precomp = None   # Force recomputation on every frame.
            out.append(eng.process_frame(f))
        return out
    finally:
        eng.close()


def test_icgn_precomp_cache_is_numerically_identical():
    """For three generated frames, caching and recomputing each frame give equal
    u, v, and correlation arrays."""
    ref = make_speckle(seed=11)
    frames = [deform(ref, exx=0.005 * k, tx=0.3 * k) for k in range(1, 4)]
    cached = _multi_frame_results(ref, frames, clear_cache_each_frame=False)
    legacy = _multi_frame_results(ref, frames, clear_cache_each_frame=True)
    for rc, rl in zip(cached, legacy):
        np.testing.assert_array_equal(rc.u, rl.u)
        np.testing.assert_array_equal(rc.v, rl.v)
        np.testing.assert_array_equal(rc.correlation, rl.correlation)


def test_icgn_precomp_cache_populated_only_for_static_reference():
    """The cache is only built for a fixed reference; it is not built with
    sequential reference update (update_reference=True)."""
    ref = make_speckle(seed=12)
    d = deform(ref, tx=0.4)
    p_static = DICParameters(method="TplMatch", subset_size=31, step_size=12,
                             search_range=15, update_reference=False,
                             n_workers=1, subpixel_method="icgn")
    eng = DICEngine(p_static)
    eng.set_reference_image(ref, roi=(60, 60, 200, 200))
    eng.process_frame(d)
    assert eng._backend._icgn_precomp is not None
    eng.close()

    p_seq = DICParameters(method="TplMatch", subset_size=31, step_size=12,
                          search_range=15, update_reference=True,
                          n_workers=1, subpixel_method="icgn")
    eng2 = DICEngine(p_seq)
    eng2.set_reference_image(ref, roi=(60, 60, 200, 200))
    eng2.process_frame(d)
    assert eng2._backend._icgn_precomp is None
    eng2.close()


def test_icgn_adaptive_precomp_cache_identical():
    """For three generated frames with adaptive reference enabled, cached and
    explicitly cleared precomputation give equal u/v arrays."""
    ref = make_speckle(seed=13)
    frames = [deform(ref, exx=0.01 * k) for k in range(1, 4)]

    def run(disable_cache: bool):
        p = DICParameters(
            method="TplMatch", subset_size=31, step_size=12, search_range=15,
            adaptive_reference=True, adaptive_update_threshold=0.95,  # Compare behavior with adaptive reference enabled
            n_workers=1, subpixel_method="icgn",
        )
        eng = DICEngine(p)
        try:
            eng.set_reference_image(ref, roi=(60, 60, 200, 200))
            out = []
            for f in frames:
                if disable_cache:
                    eng._backend._a_precomp = [None] * len(eng._backend._a_tmpl)
                out.append(eng.process_frame(f))
            return out
        finally:
            eng.close()

    cached = run(disable_cache=False)
    legacy = run(disable_cache=True)
    for rc, rl in zip(cached, legacy):
        np.testing.assert_array_equal(rc.u, rl.u)
        np.testing.assert_array_equal(rc.v, rl.v)


# ----------------------------------------------------------
# 8. Neighbor-seeded retry
# ----------------------------------------------------------
# Retry uses an accepted neighbor's affine warp as the initial estimate.
# These generated cases check prediction-distance and correlation thresholds,
# finite masks, and equality of selected arrays with retry enabled/disabled.


def _rotate(img, deg, center):
    """Rigid rotation of deg degrees about center (cv2.getRotationMatrix2D + warpAffine, cubic)."""
    M = cv2.getRotationMatrix2D(center, deg, 1.0)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_CUBIC), M




def _run_icgn(ref, defimg, roi, search_range, retry, reject=0.6,
              subset_size=21, step_size=10, n_workers=1):
    p = DICParameters(
        method="TplMatch", subset_size=subset_size, step_size=step_size,
        search_range=search_range, update_reference=False, n_workers=n_workers,
        subpixel_method="icgn", icgn_reject_zncc=reject, icgn_seed_retry=retry,
        icgn_max_iter=30,
    )
    eng = DICEngine(p)
    try:
        eng.set_reference_image(ref, roi=roi)
        return eng.process_frame(defimg)
    finally:
        eng.close()


def test_seed_retry_param_accepted():
    """icgn_seed_retry=True/False is accepted by DICParameters (the default is True)."""
    assert DICParameters().icgn_seed_retry is True
    assert DICParameters(icgn_seed_retry=False).icgn_seed_retry is False
    assert DICParameters(icgn_seed_retry=True).icgn_seed_retry is True
    assert DICParameters().icgn_seed_retry_max_dev == pytest.approx(2.0)


def test_seed_retry_prediction_gate_rejects_deviant_convergence():
    """For an undeformed generated image, a 5-pixel neighbor prediction is
    rejected at max_dev=2 and accepted with |u|<0.5 at max_dev=10."""
    ref = make_speckle(200, seed=23).astype(np.float64)
    pre = OpenCVBackend._icgn_precompute_at(ref, 75, 75, 31)   # subset31, center (75,75)
    cur = OpenCVBackend._icgn_prepare_frame(ref, "bspline5")   # Undeformed -> true displacement is 0
    # Neighbor seed: u_n=5px (fake), gradient 0 -> predicted u_pred=5, but the true value is
    # 0 -> deviation from the converged result is ~5px
    seed = (5.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    icgn = (30, 1e-3, 0.5, "bspline5", "nan")
    kw = dict(curr_f32=cur, half=15, H=200, W=200, icgn=icgn, icgn_precomp=pre)
    rejected = OpenCVBackend._icgn_seed_retry_one(
        0, 75.0, 75.0, 65.0, 75.0, seed, max_dev=2.0, **kw)
    accepted = OpenCVBackend._icgn_seed_retry_one(
        0, 75.0, 75.0, 65.0, 75.0, seed, max_dev=10.0, **kw)
    assert rejected is None, "A convergence that deviates 5px from the prediction passed the default gate"
    assert accepted is not None and abs(accepted[2]) < 0.5, \
        f"With a loose gate, the true solution (u=~0) should be accepted: {accepted}"


def test_seed_retry_selected_arrays_equal_for_small_deformation():
    """For the generated small deformation, retry ON/OFF gives equal u, v,
    correlation, grid_x, and grid_y arrays at one and eight workers."""
    ref = make_speckle(seed=0)
    d = deform(ref, exx=0.03, tx=1.2)
    for nw in (1, 8):
        off = _run_icgn(ref, d, (60, 60, ref.shape[1] - 120, ref.shape[0] - 120),
                        search_range=15, retry=False, n_workers=nw)
        on = _run_icgn(ref, d, (60, 60, ref.shape[1] - 120, ref.shape[0] - 120),
                       search_range=15, retry=True, n_workers=nw)
        np.testing.assert_array_equal(off.u, on.u)
        np.testing.assert_array_equal(off.v, on.v)
        np.testing.assert_array_equal(off.correlation, on.correlation)
        np.testing.assert_array_equal(off.grid_x, on.grid_x)
        np.testing.assert_array_equal(off.grid_y, on.grid_y)


def test_seed_retry_does_not_bypass_tight_rotation_search_boundary():
    """For a generated 12-degree rotation, retry reduces the missing-point rate
    by at most 0.02 with a 6-pixel search range. At most two recovered points may also have finite values in the wider-search result.
    On those common finite points, the median difference must be below 0.5 pixels."""
    ref = make_speckle(360, seed=3, sigma=1.5, density=12)
    center = (180.0, 180.0)
    defimg, _M = _rotate(ref, 12.0, center)
    roi = (120, 120, 120, 120)   # centered on (180,180), radius up to ~85px

    # Wider-search result used for comparison; it is not ground truth.
    base = _run_icgn(ref, defimg, roi, search_range=50, retry=False, reject=0.5)
    bfin = np.isfinite(base.u) & np.isfinite(base.v)

    # Tight search_range: at the rotation's outer edge (large displacement), the integer search misses and the point is rejected -> NaN.
    off = _run_icgn(ref, defimg, roi, search_range=6, retry=False, reject=0.6)
    on = _run_icgn(ref, defimg, roi, search_range=6, retry=True, reject=0.6)
    off_fin = np.isfinite(off.u) & np.isfinite(off.v)
    on_fin = np.isfinite(on.u) & np.isfinite(on.v)

    # Require more than 15% missing points with retry disabled.
    off_nan_rate = 1.0 - np.mean(off_fin)
    assert off_nan_rate > 0.15, f"NaN rate with OFF is too low: {off_nan_rate:.3f}"

    # A neighbor seed may rescue an ordinary IC-GN convergence failure, but it
    # must not turn the many bounded integer-search failures back into values.
    on_nan_rate = 1.0 - np.mean(on_fin)
    assert on_nan_rate >= off_nan_rate - 0.02, \
        f"retry bypassed bounded search: OFF={off_nan_rate:.3f} ON={on_nan_rate:.3f}"

    # If recovered points are also finite in the wider-search result, compare their values.
    recovered = (~off_fin) & on_fin & bfin
    assert int(recovered.sum()) <= 2
    if np.any(recovered):
        err_vs_base = np.sqrt((on.u - base.u) ** 2 + (on.v - base.v) ** 2)
        med_err = float(np.median(err_vs_base[recovered]))
        assert med_err < 0.5, \
            f"Rescued-point displacement deviates from the baseline: median={med_err:.4f}px"

    # Compare displacement values at points finite in both results.
    both = off_fin & on_fin
    np.testing.assert_array_equal(off.u[both], on.u[both])
    np.testing.assert_array_equal(off.v[both], on.v[both])


def test_seed_retry_does_not_relax_rejection():
    """For this generated rotation at reject=0.999, finite-u points retain
    zero-mean normalized cross-correlation (ZNCC) >= reject-1e-6 with retry
    ON/OFF. Shared finite-u points retain equal displacement values."""
    ref = make_speckle(360, seed=3, sigma=1.5, density=12)
    defimg, _M = _rotate(ref, 12.0, (180.0, 180.0))
    roi = (120, 120, 120, 120)
    reject = 0.999
    off = _run_icgn(ref, defimg, roi, search_range=6, retry=False, reject=reject)
    on = _run_icgn(ref, defimg, roi, search_range=6, retry=True, reject=reject)
    # Premise: a substantial number of rejections occur at the high threshold (confirms the test condition is valid, i.e., there is room for rescue).
    assert np.mean(~np.isfinite(off.u)) > 0.1, "No rejections occurred at reject=0.999 (test condition not met)"

    off_fin = np.isfinite(off.u)
    on_fin = np.isfinite(on.u)
    # Check the correlation threshold on finite-u points with retry enabled.
    on_corr = on.correlation[on_fin]
    assert on_corr.size > 0
    assert float(on_corr.min()) >= reject - 1e-6, \
        f"Rescued-point correlation is below the threshold: min={float(on_corr.min()):.6f} < reject={reject}"
    # Every finite point with OFF is naturally >= reject as well (the first-pass acceptance condition).
    assert float(off.correlation[off_fin].min()) >= reject - 1e-6
    # Values at points that pass on the first pass are unchanged by retry.
    both = off_fin & on_fin
    np.testing.assert_array_equal(off.u[both], on.u[both])
    np.testing.assert_array_equal(off.v[both], on.v[both])


def test_seed_retry_no_rescue_when_reject_above_all():
    """For this generated rotation, a threshold above the probe's best
    correlation leaves no finite-u points with retry ON or OFF."""
    ref = make_speckle(360, seed=3, sigma=1.5, density=12)
    defimg, _M = _rotate(ref, 12.0, (180.0, 180.0))
    roi = (120, 120, 120, 120)
    # Probe the best first-pass correlation with reject=0.0, then exceed it.
    probe = _run_icgn(ref, defimg, roi, search_range=6, retry=False, reject=0.0)
    best = float(np.nanmax(probe.correlation))
    reject = min(0.999999, best + (1.0 - best) * 0.5 + 1e-4)  # Reliably higher than the best
    off = _run_icgn(ref, defimg, roi, search_range=6, retry=False, reject=reject)
    on = _run_icgn(ref, defimg, roi, search_range=6, retry=True, reject=reject)
    # Not a single point passes on the first pass -> no seed -> retry cannot rescue either.
    assert not np.any(np.isfinite(off.u)), "Finite points remain even though reject is higher than the best correlation"
    assert not np.any(np.isfinite(on.u)), "Retry rescued a point with no seed (the threshold has been relaxed)"
    np.testing.assert_array_equal(np.isfinite(off.u), np.isfinite(on.u))


# ----------------------------------------------------------
# 9. Rigid rotation and the evaluation-anchor convention
# ----------------------------------------------------------
# Fitting an affine transform against DICResult.grid_x/grid_y (tracked positions)
# as if they were reference coordinates yields 2I - A^-1 rather than A for a
# rigid rotation. The tests check the affine fit on ref_x/ref_y against the
# known rotation and verify the tracked-coordinate convention. The pointwise
# displacement check requires over 95% finite values and median error below
# 0.05 px for this one synthetic image pair; it does not test radius dependence.


def _affine_fit_uv(u, v, x, y):
    """Least-squares affine fit of u(x,y), v(x,y) -> returns A = I + grad(u)."""
    m = np.isfinite(u) & np.isfinite(v)
    D = np.column_stack([x[m], y[m], np.ones(int(m.sum()))])
    cu = np.linalg.lstsq(D, u[m], rcond=None)[0]
    cv_ = np.linalg.lstsq(D, v[m], rcond=None)[0]
    return np.array([[1.0 + cu[0], cu[1]], [cv_[0], 1.0 + cv_[1]]])


def test_icgn_five_degree_rotation_reference_fit_within_tolerance():
    """For a generated 5-degree rotation, reference-grid affine-fit matrix
    error is below 1e-3 and median finite displacement error is below 0.05 px."""
    ref = make_speckle(size=320, seed=3)
    center = (160.0, 160.0)
    M = cv2.getRotationMatrix2D(center, 5.0, 1.0)
    cur = cv2.warpAffine(ref, M, ref.shape[::-1], flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT)

    res = _run(ref, cur, subpixel="icgn", search_range=20)
    u = res.u.ravel().astype(np.float64)
    v = res.v.ravel().astype(np.float64)
    x0 = res.ref_x.ravel().astype(np.float64)
    y0 = res.ref_y.ravel().astype(np.float64)

    # (1) Reference-grid affine fit agrees with the imposed rotation within 1e-3.
    A_fit = _affine_fit_uv(u, v, x0, y0)
    A_gt = np.asarray(M[:, :2], dtype=np.float64)
    assert np.abs(A_fit - A_gt).max() < 1.0e-3

    # (2) Per-point displacement error for this synthetic pair (truth = forward map M).
    pts = np.column_stack([x0, y0])
    ut = (A_gt @ pts.T).T + M[:, 2] - pts
    err = np.hypot(u - ut[:, 0], v - ut[:, 1])
    fin = np.isfinite(err)
    assert fin.mean() > 0.95
    assert np.median(err[fin]) < 0.05


def test_grid_xy_is_tracked_position_not_reference_grid():
    """For this generated rotation, grid_x equals ref_x plus finite u.
    Fitting on tracked coordinates approximates 2I - A^-1 within 1e-3."""
    ref = make_speckle(size=320, seed=3)
    M = cv2.getRotationMatrix2D((160.0, 160.0), 5.0, 1.0)
    cur = cv2.warpAffine(ref, M, ref.shape[::-1], flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT)

    res = _run(ref, cur, subpixel="icgn", search_range=20)
    u = res.u.ravel().astype(np.float64)
    v = res.v.ravel().astype(np.float64)

    # grid_x equals ref_x + finite u; rejected points use zero displacement.
    np.testing.assert_allclose(
        res.grid_x.ravel(), (res.ref_x + np.nan_to_num(res.u)).ravel(), atol=1e-5)

    # Fitting on tracked coordinates approximates 2I - A^-1 within 1e-3.
    gx = res.grid_x.ravel().astype(np.float64)
    gy = res.grid_y.ravel().astype(np.float64)
    A_def = _affine_fit_uv(u, v, gx, gy)
    Minv = cv2.invertAffineTransform(M)
    pred = 2.0 * np.eye(2) - np.asarray(Minv[:, :2], dtype=np.float64)
    assert np.abs(A_def - pred).max() < 1.0e-3


def test_ref_xy_restores_reference_grid_with_nan():
    """ref_x/ref_y: returns the reference position as-is even for a NaN-rejected point
    (where grid_x has not moved)."""
    from src.core.dic_engine import DICResult

    gx0, gy0 = np.meshgrid(np.arange(3, dtype=np.float32) * 10 + 50,
                           np.arange(2, dtype=np.float32) * 10 + 40)
    disp = np.zeros((2, 3, 2), dtype=np.float32)
    disp[..., 0] = 1.5
    disp[..., 1] = -0.5
    disp[0, 1] = np.nan          # Rejected point
    zeros = np.zeros((2, 3), dtype=np.float32)
    gx = gx0 + np.where(np.isfinite(disp[..., 0]), disp[..., 0], 0.0)
    gy = gy0 + np.where(np.isfinite(disp[..., 1]), disp[..., 1], 0.0)
    r = DICResult(displacements=disp, correlation=zeros, exx=zeros, eyy=zeros,
                  exy=zeros, grid_x=gx, grid_y=gy)
    np.testing.assert_allclose(r.ref_x, gx0, atol=1e-6)
    np.testing.assert_allclose(r.ref_y, gy0, atol=1e-6)


@pytest.fixture(autouse=True)
def _release_created_test_objects(monkeypatch):
    created = []
    original = DICEngine.__init__
    def tracked_init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        created.append(self)
    monkeypatch.setattr(DICEngine, "__init__", tracked_init)
    yield
    for obj in reversed(created):
        obj.close()
