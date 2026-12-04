"""Step unit tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))



from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile

from src.preprocess import stack_io
from src.preprocess.steps import (
    BCAdjustStep,
    CLAHEStep,
    FixedPatternRemovalStep,
    GaussianBlurStep,
    I0CorrectionStep,
    LogTransformStep,
    OutlierRemovalStep,
    RoiOutsideImageError,
    TemporalAverageStep,
    apply_bc_to_uint8,
)


# ============================================================
# I0CorrectionStep
# ============================================================

def test_i0_correction_divides_stack(tmp_path: Path) -> None:
    bg = np.full((4, 4), 2.0, dtype=np.float32)
    bg_path = tmp_path / "bg.tif"
    tifffile.imwrite(str(bg_path), bg)

    stack = np.full((3, 4, 4), 6.0, dtype=np.float32)
    step = I0CorrectionStep(bg_path=str(bg_path))
    out = step.apply(stack, ctx={})
    assert out.dtype == np.float32
    assert out.shape == stack.shape
    np.testing.assert_allclose(out, 3.0)


def test_i0_correction_safe_divide_by_zero(tmp_path: Path) -> None:
    bg = np.zeros((4, 4), dtype=np.float32)
    bg[0, 0] = 1.0
    bg_path = tmp_path / "bg.tif"
    tifffile.imwrite(str(bg_path), bg)

    frame = np.full((4, 4), 5.0, dtype=np.float32)
    step = I0CorrectionStep(bg_path=str(bg_path))
    out = step.apply(frame, ctx={})
    assert out[0, 0] == pytest.approx(5.0)
    assert np.all(out[bg == 0] == 0.0)
    assert np.all(np.isfinite(out))


def test_i0_correction_shape_mismatch_raises(tmp_path: Path) -> None:
    bg_path = tmp_path / "bg.tif"
    tifffile.imwrite(str(bg_path), np.ones((5, 5), dtype=np.float32))
    step = I0CorrectionStep(bg_path=str(bg_path))
    with pytest.raises(ValueError):
        step.apply(np.ones((4, 4), dtype=np.float32), ctx={})


@pytest.mark.parametrize(
    ("suffix", "tifffile_available"),
    [(".tif", True), (".png", True), (".tif", False)],
    ids=["tiff", "png", "tiff-without-tifffile"],
)
def test_i0_correction_colour_background_uses_luma_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str, tifffile_available: bool,
) -> None:
    # tifffile returns the stored RGB order and OpenCV returns BGR. A TIFF read
    # without tifffile also comes from OpenCV. The gray value must be
    # 0.299 R + 0.587 G + 0.114 B for each of the three routes.
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 200, 50, 10
    bg_path = tmp_path / f"bg_colour{suffix}"
    if suffix == ".png":
        assert cv2.imwrite(str(bg_path), rgb[..., ::-1])  # OpenCV writes BGR
    else:
        tifffile.imwrite(str(bg_path), rgb, photometric="rgb")
    if not tifffile_available:
        monkeypatch.setattr(stack_io, "tifffile", None)
    out = I0CorrectionStep(bg_path=str(bg_path)).apply(
        np.full((4, 4), 90.29, dtype=np.float32), ctx={}
    )
    np.testing.assert_allclose(
        out, 90.29 / (0.299 * 200 + 0.587 * 50 + 0.114 * 10), rtol=1e-4
    )


# ============================================================
# OutlierRemovalStep
# ============================================================

def test_outlier_removal_replaces_bright_spike() -> None:
    img = np.ones((5, 5), dtype=np.float32)
    img[2, 2] = 5.0  # an outlying bright pixel
    step = OutlierRemovalStep(radius=1, threshold=0.5, which="Bright")
    out = step.apply(img, ctx={})
    # The central hot pixel should be replaced with the median (=1.0)
    assert out[2, 2] == pytest.approx(1.0)
    # The surroundings are unchanged
    assert out[0, 0] == pytest.approx(1.0)


def test_outlier_removal_preserves_below_threshold() -> None:
    img = np.ones((5, 5), dtype=np.float32)
    img[2, 2] = 1.05  # difference of 0.05 is below the 0.10 threshold
    step = OutlierRemovalStep(radius=1, threshold=0.10, which="Bright")
    out = step.apply(img, ctx={})
    # threshold=0.10, so a difference of 0.05 is not replaced
    assert out[2, 2] == pytest.approx(1.05)


def test_outlier_removal_dark_mode() -> None:
    img = np.ones((5, 5), dtype=np.float32)
    img[2, 2] = 0.1
    step = OutlierRemovalStep(radius=1, threshold=0.5, which="Dark")
    out = step.apply(img, ctx={})
    assert out[2, 2] == pytest.approx(1.0)


def test_outlier_removal_stack_applies_per_slice() -> None:
    stack = np.ones((3, 5, 5), dtype=np.float32)
    stack[1, 2, 2] = 5.0
    step = OutlierRemovalStep(radius=1, threshold=0.5, which="Bright")
    out = step.apply(stack, ctx={})
    assert out[1, 2, 2] == pytest.approx(1.0)
    # Other frames should be unchanged
    np.testing.assert_allclose(out[0], 1.0)
    np.testing.assert_allclose(out[2], 1.0)


def test_outlier_removal_cv2_path_matches_scipy_for_radius_2() -> None:
    """Compare radius-2 OpenCV and SciPy outputs on this seeded image.
    Only interior pixels are checked, with absolute tolerance 1e-5."""
    rng = np.random.default_rng(seed=20260524)
    img = rng.uniform(0, 100, size=(32, 32)).astype(np.float32)

    # 1) cv2 path (radius=2 -> ksize=5)
    step = OutlierRemovalStep(radius=2, threshold=0.01, which="Bright")
    out_cv2 = step.apply(img, ctx={})

    # 2) scipy path (bypass the cv2 fast path)
    from scipy.ndimage import median_filter
    med_scipy = median_filter(img, size=5, mode="nearest")
    if step.which == "Bright":
        mask = (img - med_scipy) > step.threshold
    out_scipy = np.where(mask, med_scipy, img).astype(np.float32)

    # Compare the interior, excluding the outer 2 pixels
    interior = (slice(2, -2), slice(2, -2))
    np.testing.assert_allclose(out_cv2[interior], out_scipy[interior], atol=1e-5)


def test_outlier_removal_large_radius_falls_back_to_scipy() -> None:
    """radius=3 (ksize=7) also works via the scipy path, since
    cv2.medianBlur does not support float32 with a 7 x 7 window."""
    img = np.ones((10, 10), dtype=np.float32)
    img[5, 5] = 99.0
    step = OutlierRemovalStep(radius=3, threshold=0.5, which="Bright")
    out = step.apply(img, ctx={})
    # Processing completes even with ksize=7
    assert out[5, 5] == pytest.approx(1.0)
    assert out.shape == img.shape


# ============================================================
# BCAdjustStep
# ============================================================

def test_bc_adjust_writes_min_max_to_ctx() -> None:
    stack = np.zeros((3, 10, 10), dtype=np.float32)
    stack[1, 2:5, 3:7] = np.linspace(0.2, 0.75, 12, dtype=np.float32).reshape(3, 4)
    step = BCAdjustStep(roi_x=3, roi_y=2, roi_width=4, roi_height=3, ref_slice=1)
    ctx: dict = {}
    out = step.apply(stack, ctx)
    # Pixel values are unchanged
    np.testing.assert_array_equal(out, stack)
    assert "bc_min" in ctx and "bc_max" in ctx
    assert ctx["bc_min"] == pytest.approx(stack[1, 2:5, 3:7].min())
    assert ctx["bc_max"] == pytest.approx(stack[1, 2:5, 3:7].max())


def test_bc_adjust_raises_on_out_of_bounds_roi() -> None:
    """An ROI extending beyond the image raises RoiOutsideImageError."""
    stack = np.ones((3, 5, 5), dtype=np.float32)
    step = BCAdjustStep(roi_x=3, roi_y=3, roi_width=5, roi_height=5, ref_slice=1)
    with pytest.raises(RoiOutsideImageError, match="ROI extends beyond the image") as raised:
        step.apply(stack, ctx={})
    assert isinstance(raised.value, ValueError)
    assert raised.value.step_name == "bc_adjust"

    # Width and height 0 measure from the corner to the image edge, so a
    # corner outside a smaller image is the same mismatch.
    edge = BCAdjustStep(roi_x=6, roi_y=0, roi_width=0, roi_height=0, ref_slice=1)
    with pytest.raises(RoiOutsideImageError):
        edge.apply(stack, ctx={})



def test_bc_adjust_raises_on_negative_roi() -> None:
    stack = np.ones((3, 5, 5), dtype=np.float32)
    step = BCAdjustStep(roi_x=-1, roi_y=0, roi_width=2, roi_height=2, ref_slice=0)
    with pytest.raises(ValueError, match="ROI coordinates must be nonnegative"):
        step.apply(stack, ctx={})


def test_bc_adjust_short_circuits_when_already_measured() -> None:
    """If ``ctx`` already has bc_min/max and no ref_slice_data, do not
    re-measure (short circuit for streaming)."""
    stack = np.ones((3, 5, 5), dtype=np.float32) * 7.0  # measuring the ROI would give 7.0
    step = BCAdjustStep(roi_x=0, roi_y=0, roi_width=3, roi_height=3, ref_slice=1)
    ctx = {"bc_min": 0.5, "bc_max": 0.9}
    out = step.apply(stack, ctx)
    np.testing.assert_array_equal(out, stack)
    # The ctx values should not be overwritten
    assert ctx["bc_min"] == 0.5
    assert ctx["bc_max"] == 0.9


def test_bc_adjust_uses_ref_slice_data_from_ctx() -> None:
    """``ctx['ref_slice_data']`` takes priority (GUI preview path)."""
    frame = np.zeros((10, 10), dtype=np.float32)  # the input frame doesn't matter here
    ref = np.zeros((10, 10), dtype=np.float32)
    ref[0:3, 0:3] = 0.7  # inside the ROI
    step = BCAdjustStep(roi_x=0, roi_y=0, roi_width=3, roi_height=3)
    ctx = {"ref_slice_data": ref}
    step.apply(frame, ctx)
    assert ctx["bc_min"] == pytest.approx(0.7)
    assert ctx["bc_max"] == pytest.approx(0.7 + 1e-6)  # all values equal, so max=min+epsilon


# ============================================================
# apply_bc_to_uint8
# ============================================================

def test_apply_bc_to_uint8_clips_and_scales() -> None:
    arr = np.array([0.0, 0.5, 0.75, 1.0, 1.5], dtype=np.float32)
    out = apply_bc_to_uint8(arr, bc_min=0.5, bc_max=1.0)
    assert out.dtype == np.uint8
    # 0.0 -> clamped to lower bound -> 0
    # 0.5 -> 0
    # 1.0 -> 255
    # 1.5 -> clamped to upper bound -> 255
    assert out[0] == 0
    assert out[1] == 0
    assert out[2] == 127
    assert out[3] == 255
    assert out[4] == 255


# ============================================================
# LogTransformStep
# ============================================================

def test_log_transform_inverts_to_linear_mu() -> None:
    """A known μt -> exp(-μt) -> -ln() should recover μt."""
    mu_t = np.array([[0.1, 0.5], [1.0, 2.0]], dtype=np.float32)
    intensity = np.exp(-mu_t).astype(np.float32)
    step = LogTransformStep(norm=1.0, sign="negative")
    out = step.apply(intensity, ctx={})
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, mu_t, atol=1e-5)


def test_log_transform_clipping_at_zero() -> None:
    """An input of 0 is clipped to -ln(clip_min)."""
    img = np.zeros((4, 4), dtype=np.float32)
    step = LogTransformStep(norm=1.0, clip_min=1e-6, sign="negative")
    out = step.apply(img, ctx={})
    expected = -np.log(1e-6)
    np.testing.assert_allclose(out, expected, atol=1e-5)
    assert np.all(np.isfinite(out))


def test_log_transform_sign_toggle() -> None:
    img = np.full((3, 3), np.e, dtype=np.float32)  # ln(e)=1
    neg = LogTransformStep(sign="negative").apply(img, ctx={})
    pos = LogTransformStep(sign="positive").apply(img, ctx={})
    np.testing.assert_allclose(neg, -1.0, atol=1e-5)
    np.testing.assert_allclose(pos, 1.0, atol=1e-5)


def test_log_transform_invalid_norm_raises() -> None:
    with pytest.raises(ValueError, match="norm"):
        LogTransformStep(norm=0.0).apply(np.ones((2, 2), dtype=np.float32), ctx={})


@pytest.mark.parametrize("name", ["norm", "clip_min"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_log_transform_nonfinite_setting_raises(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        LogTransformStep(**{name: value}).apply(
            np.ones((2, 2), dtype=np.float32), ctx={}
        )


def test_log_transform_invalid_sign_raises() -> None:
    with pytest.raises(ValueError, match="sign"):
        LogTransformStep(sign="bogus").apply(
            np.ones((2, 2), dtype=np.float32), ctx={}
        )


def test_log_transform_roundtrip_dict() -> None:
    s = LogTransformStep(norm=2.5, clip_min=1e-5, sign="positive")
    s2 = LogTransformStep.from_dict(s.to_dict())
    assert s2.norm == 2.5
    assert s2.clip_min == 1e-5
    assert s2.sign == "positive"


# ============================================================
# TemporalAverageStep
# ============================================================

def test_temporal_average_uniform_3frame() -> None:
    """A 3-frame average of 3 frames matches the arithmetic mean near the
    center."""
    s = np.stack(
        [
            np.full((4, 4), 1.0, dtype=np.float32),
            np.full((4, 4), 2.0, dtype=np.float32),
            np.full((4, 4), 3.0, dtype=np.float32),
        ],
        axis=0,
    )
    step = TemporalAverageStep(n_frames=3, mode="centered")
    out = step.apply(s, ctx={})
    # The window shrinks at the edges: t=0 -> mean(s[0], s[1]) = 1.5, t=1 -> mean(all) = 2.0, t=2 -> 2.5
    np.testing.assert_allclose(out[0], 1.5, atol=1e-5)
    np.testing.assert_allclose(out[1], 2.0, atol=1e-5)
    np.testing.assert_allclose(out[2], 2.5, atol=1e-5)


def test_temporal_average_reduces_gaussian_noise() -> None:
    """Check that seeded Gaussian-noise variance is below three times sigma²/9."""
    rng = np.random.default_rng(seed=20260523)
    n_t = 50
    sigma = 1.0
    base = np.full((32, 32), 5.0, dtype=np.float32)
    noisy = base[None] + rng.normal(0.0, sigma, size=(n_t, 32, 32)).astype(
        np.float32
    )
    step = TemporalAverageStep(n_frames=9, mode="centered")
    out = step.apply(noisy, ctx={})
    # Measure variance near the center (where the window is full)
    mid = out[20:30]  # a full 9-frame window
    observed_var = float(np.var(mid))
    expected_var = sigma ** 2 / 9.0
    # Allow some margin (up to 3x)
    assert observed_var < 3.0 * expected_var


def test_temporal_average_boundary_clipped() -> None:
    """At the leading/trailing frames, average only over the available range."""
    s = np.arange(5, dtype=np.float32).reshape(5, 1, 1)  # values 0,1,2,3,4
    step = TemporalAverageStep(n_frames=3, mode="centered")
    out = step.apply(s, ctx={})
    # t=0: mean(0,1) = 0.5
    # t=1: mean(0,1,2) = 1.0
    # t=2: mean(1,2,3) = 2.0
    # t=3: mean(2,3,4) = 3.0
    # t=4: mean(3,4) = 3.5
    expected = np.array([0.5, 1.0, 2.0, 3.0, 3.5], dtype=np.float32)
    np.testing.assert_allclose(out.reshape(5), expected, atol=1e-5)


def test_temporal_average_trailing_mode() -> None:
    s = np.arange(5, dtype=np.float32).reshape(5, 1, 1)
    step = TemporalAverageStep(n_frames=3, mode="trailing")
    out = step.apply(s, ctx={})
    # t=0: mean(0) = 0
    # t=1: mean(0,1) = 0.5
    # t=2: mean(0,1,2) = 1.0
    # t=3: mean(1,2,3) = 2.0
    # t=4: mean(2,3,4) = 3.0
    expected = np.array([0.0, 0.5, 1.0, 2.0, 3.0], dtype=np.float32)
    np.testing.assert_allclose(out.reshape(5), expected, atol=1e-5)


def test_temporal_average_2d_with_neighbors_in_ctx() -> None:
    """A 2D input averaged with neighbors from ctx (GUI preview path)."""
    cur = np.full((3, 3), 5.0, dtype=np.float32)
    n1 = np.full((3, 3), 3.0, dtype=np.float32)
    n2 = np.full((3, 3), 4.0, dtype=np.float32)
    step = TemporalAverageStep(n_frames=3, mode="centered")
    out = step.apply(cur, ctx={"_temporal_neighbors": [n1, n2]})
    # mean(3, 4, 5) = 4.0
    np.testing.assert_allclose(out, 4.0, atol=1e-5)


def test_temporal_average_2d_without_neighbors_passthrough() -> None:
    cur = np.full((3, 3), 7.0, dtype=np.float32)
    step = TemporalAverageStep(n_frames=3)
    out = step.apply(cur, ctx={})  # no neighbors -> returned unchanged
    np.testing.assert_array_equal(out, cur)


def test_temporal_average_invalid_n_raises() -> None:
    with pytest.raises(ValueError, match="n_frames"):
        TemporalAverageStep(n_frames=0).apply(
            np.zeros((3, 2, 2), dtype=np.float32), ctx={}
        )


def test_temporal_average_invalid_mode_raises() -> None:
    with pytest.raises(ValueError, match="mode"):
        TemporalAverageStep(mode="bogus").apply(
            np.zeros((3, 2, 2), dtype=np.float32), ctx={}
        )


def test_temporal_average_roundtrip_dict() -> None:
    s = TemporalAverageStep(n_frames=5, mode="trailing", weights="uniform")
    s2 = TemporalAverageStep.from_dict(s.to_dict())
    assert s2.n_frames == 5
    assert s2.mode == "trailing"
    assert s2.weights == "uniform"


# ============================================================
# GaussianBlurStep
# ============================================================

def test_gaussian_blur_spreads_spike() -> None:
    """Blurring a spike signal spreads the spike out and lowers its value."""
    img = np.zeros((11, 11), dtype=np.float32)
    img[5, 5] = 100.0
    step = GaussianBlurStep(sigma=1.0)
    out = step.apply(img, ctx={})
    assert out.dtype == np.float32
    # The central spike spreads out, lowering its value
    assert out[5, 5] < 100.0
    # It leaks into the surroundings
    assert out[5, 6] > 0.0
    # The DC component (sum) is preserved (excluding edge leakage)
    np.testing.assert_allclose(float(out.sum()), 100.0, rtol=1e-3)


def test_gaussian_blur_preserves_dc() -> None:
    img = np.full((20, 20), 42.0, dtype=np.float32)
    step = GaussianBlurStep(sigma=2.0)
    out = step.apply(img, ctx={})
    # Blurring a uniform image yields a uniform image
    np.testing.assert_allclose(out, 42.0, atol=1e-4)


def test_gaussian_blur_stack_per_frame() -> None:
    """For a 3D input, each frame is blurred independently."""
    stack = np.zeros((3, 9, 9), dtype=np.float32)
    stack[0, 4, 4] = 50.0
    stack[2, 4, 4] = 80.0
    step = GaussianBlurStep(sigma=0.8)
    out = step.apply(stack, ctx={})
    assert out.shape == stack.shape
    assert out[0, 4, 4] < 50.0  # the spike in frame 0 spreads out
    assert out[1, 4, 4] == pytest.approx(0.0, abs=1e-6)  # frame 1 was originally 0
    assert out[2, 4, 4] < 80.0


def test_gaussian_blur_zero_sigma_raises() -> None:
    img = np.ones((4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="sigma"):
        GaussianBlurStep(sigma=0.0).apply(img, ctx={})


def test_gaussian_blur_roundtrip_dict() -> None:
    s = GaussianBlurStep(sigma=1.5, truncate=4.0)
    s2 = GaussianBlurStep.from_dict(s.to_dict())
    assert s2.sigma == 1.5
    assert s2.truncate == 4.0


# ============================================================
# FixedPatternRemovalStep
# ============================================================

def _make_contaminated_stack(
    T: int = 20, H: int = 32, W: int = 32,
    roi: tuple[int, int, int, int] = (10, 10, 8, 8),
    contam_value: float = -0.5,
    material_seed: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Return seeded independent noise frames with and without a fixed ROI offset.

    A unit baseline and per-frame Gaussian noise form the reference stack.
    The offset is contam_value inside the ROI and zero outside.
    """
    rng = np.random.default_rng(material_seed)
    baseline = 1.0
    # Independent per-frame Gaussian noise around the baseline
    material = baseline + rng.normal(0, 0.05, size=(T, H, W)).astype(np.float32)
    # Contamination mask
    x, y, rw, rh = roi
    contam = np.zeros((H, W), dtype=np.float32)
    contam[y:y + rh, x:x + rw] = contam_value
    contaminated = material + contam[None]
    return contaminated.astype(np.float32), material.astype(np.float32)


def test_fixed_pattern_area_outside_the_image_names_the_step() -> None:
    step = FixedPatternRemovalStep(roi_x=2, roi_y=2, roi_width=4, roi_height=2)
    with pytest.raises(RoiOutsideImageError, match="ROI extends beyond the image") as raised:
        step.make_roi_mask((5, 5))
    assert raised.value.step_name == "fixed_pattern_removal"
    assert step.make_roi_mask((6, 6)).sum() == 8


def test_fixed_pattern_subtract_roi_mean_near_synthetic_reference() -> None:
    """Compare ROI means with the synthetic reference using tolerance 0.1."""
    contaminated, material = _make_contaminated_stack()
    step = FixedPatternRemovalStep(
        roi_x=10, roi_y=10, roi_width=8, roi_height=8,
        mode="subtract", n_sample_frames=20,
    )
    out = step.apply(contaminated, ctx={})
    # The frame-average within the ROI should be close to the frame-average of material
    roi_out = out[:, 10:18, 10:18]
    roi_true = material[:, 10:18, 10:18]
    # Compare scalar ROI means with absolute tolerance 0.1
    np.testing.assert_allclose(
        np.mean(roi_out), np.mean(roi_true), atol=0.1
    )
    # Outside the ROI, nothing changes
    np.testing.assert_allclose(out[:, 0:5, 0:5], contaminated[:, 0:5, 0:5])


def test_fixed_pattern_uses_ctx_when_provided() -> None:
    """If ctx['fixed_pattern_map'] is present, subtract it directly
    (do not re-estimate)."""
    contaminated, _ = _make_contaminated_stack()
    step = FixedPatternRemovalStep(
        roi_x=10, roi_y=10, roi_width=8, roi_height=8, mode="subtract"
    )
    # Provide a known contamination map (-0.5 across the ROI)
    fixed_map = np.zeros((32, 32), dtype=np.float32)
    fixed_map[10:18, 10:18] = -0.5
    out = step.apply(contaminated, ctx={"fixed_pattern_map": fixed_map})
    # Within the ROI for each frame: contaminated - (-0.5) = contaminated + 0.5
    np.testing.assert_allclose(
        out[0, 10:18, 10:18],
        contaminated[0, 10:18, 10:18] + 0.5,
        atol=1e-5,
    )


def test_fixed_pattern_subtract_2d_with_ctx_map() -> None:
    """Also works for a 2D input if the ctx map is provided (streaming path)."""
    frame = np.full((10, 10), 2.0, dtype=np.float32)
    frame[3:6, 4:7] = 1.5  # contamination
    cmap = np.zeros((10, 10), dtype=np.float32)
    cmap[3:6, 4:7] = -0.5
    step = FixedPatternRemovalStep(
        roi_x=4, roi_y=3, roi_width=3, roi_height=3, mode="subtract"
    )
    out = step.apply(frame, ctx={"fixed_pattern_map": cmap})
    # Inside the ROI: 1.5 - (-0.5) = 2.0 (= baseline)
    np.testing.assert_allclose(out[3:6, 4:7], 2.0, atol=1e-5)
    # Outside the ROI: unchanged
    np.testing.assert_allclose(out[0, 0], 2.0)


def test_fixed_pattern_subtract_2d_no_ctx_is_noop() -> None:
    """A 2D input with no map in ctx returns unchanged (safe fallback for
    the preview path)."""
    frame = np.full((5, 5), 3.0, dtype=np.float32)
    step = FixedPatternRemovalStep(
        roi_x=0, roi_y=0, roi_width=2, roi_height=2, mode="subtract"
    )
    out = step.apply(frame, ctx={})
    np.testing.assert_array_equal(out, frame)


def test_fixed_pattern_roi_validation() -> None:
    """An out-of-bounds / negative / zero-sized ROI raises an error."""
    stack = np.ones((3, 10, 10), dtype=np.float32)
    # size 0
    with pytest.raises(ValueError, match="roi_width and roi_height must be at least 1"):
        FixedPatternRemovalStep(roi_x=0, roi_y=0, roi_width=0, roi_height=0).apply(
            stack, ctx={}
        )
    # negative coordinate
    with pytest.raises(ValueError, match="ROI coordinates must be nonnegative"):
        FixedPatternRemovalStep(
            roi_x=-1, roi_y=0, roi_width=3, roi_height=3
        ).apply(stack, ctx={})
    # out of bounds (a ValueError subclass that names the step)
    with pytest.raises(RoiOutsideImageError, match="ROI extends beyond the image"):
        FixedPatternRemovalStep(
            roi_x=8, roi_y=8, roi_width=5, roi_height=5
        ).apply(stack, ctx={})


def test_fixed_pattern_inpaint_fills_roi_with_tolerated_outside_quantization() -> None:
    """Check the filled ROI mean and a distant region on this seeded image.

    The step rescales the whole image through uint16 before OpenCV inpainting;
    use absolute tolerance 1e-4 for the distant region.
    """
    rng = np.random.default_rng(7)
    img = rng.uniform(0.5, 1.5, size=(40, 40)).astype(np.float32)
    img[15:20, 15:20] = 0.1  # Low-intensity synthetic patch
    step = FixedPatternRemovalStep(
        roi_x=15, roi_y=15, roi_width=5, roi_height=5,
        mode="inpaint", inpaint_radius=3.0,
    )
    out = step.apply(img, ctx={})
    # A region well away from the ROI changes only by about the uint16 quantization error
    np.testing.assert_allclose(out[0:10, 0:10], img[0:10, 0:10], atol=1e-4)
    # Inside the ROI: no longer the original 0.1, approaching the surrounding typical value (~1.0)
    roi_out_mean = float(np.mean(out[15:20, 15:20]))
    assert 0.4 < roi_out_mean < 1.5, f"inpaint result did not reach the surrounding level: {roi_out_mean}"


def test_fixed_pattern_invalid_mode_raises() -> None:
    stack = np.ones((3, 5, 5), dtype=np.float32)
    step = FixedPatternRemovalStep(
        roi_x=0, roi_y=0, roi_width=2, roi_height=2, mode="bogus"
    )
    with pytest.raises(ValueError, match="mode"):
        step.apply(stack, ctx={})


def test_fixed_pattern_roundtrip_dict() -> None:
    s = FixedPatternRemovalStep(
        roi_x=5, roi_y=7, roi_width=20, roi_height=15,
        mode="inpaint", n_sample_frames=30, inpaint_radius=4.5,
        threshold_sigma=5.0, threshold_dilate=2,
    )
    s2 = FixedPatternRemovalStep.from_dict(s.to_dict())
    assert s2.roi_x == 5
    assert s2.roi_y == 7
    assert s2.roi_width == 20
    assert s2.roi_height == 15
    assert s2.mode == "inpaint"
    assert s2.n_sample_frames == 30
    assert s2.inpaint_radius == 4.5
    assert s2.threshold_sigma == 5.0
    assert s2.threshold_dilate == 2


def test_fixed_pattern_threshold_preserves_sampled_background_pixel() -> None:
    """Check thresholded subtraction at a bright patch and one other ROI pixel.

    The seeded example checks pixel selection, not statistical significance
    or whether selected pixels represent physical contamination.
    """
    # A uniform background + one strong contamination spot
    H, W = 32, 32
    rng = np.random.default_rng(42)
    background = 1.0 + rng.normal(0, 0.02, size=(H, W)).astype(np.float32)
    # Contamination spot (bright, center +0.5)
    background[15:18, 15:18] += 0.5
    # 3D stack: average over 5 frames (simplified)
    stack = np.stack([background] * 5, axis=0)
    step = FixedPatternRemovalStep(
        roi_x=12, roi_y=12, roi_width=10, roi_height=10,
        mode="subtract", threshold_sigma=3.0, threshold_dilate=1,
    )
    out = step.apply(stack, ctx={})
    # The contamination spot (15:18, 15:18) should be subtracted (close to the surrounding level)
    assert out[0, 16, 16] < 1.4, f"Expected subtraction at hot spot, got {out[0,16,16]}"
    # The sampled ROI pixel outside the added patch is unchanged
    np.testing.assert_allclose(out[0, 13, 13], background[13, 13], atol=1e-5)
    # Outside the ROI, also unchanged
    np.testing.assert_allclose(out[0, 0, 0], background[0, 0], atol=1e-5)


def test_fixed_pattern_auto_inpaint_lowers_sampled_dot_pixel() -> None:
    """Check that auto_inpaint lowers the sampled bright-dot pixel below 1.3."""
    # Background + isolated bright dot
    rng = np.random.default_rng(42)
    H, W = 64, 64
    background = 1.0 + rng.normal(0, 0.02, size=(H, W)).astype(np.float32)
    # Single hot dot
    bg_with_dot = background.copy()
    bg_with_dot[30:33, 30:33] += 0.5  # 3x3 hot dot
    stack = np.stack([bg_with_dot] * 6, axis=0)

    step = FixedPatternRemovalStep(
        roi_x=20, roi_y=20, roi_width=24, roi_height=24,
        mode="auto_inpaint", threshold_sigma=3.0, threshold_dilate=1,
    )
    out = step.apply(stack, ctx={})
    # Dot should be removed: pixel value should be near background level
    # (not the original 1.5)
    assert out[0, 31, 31] < 1.3, (
        f"Dot not removed: out[0,31,31]={out[0,31,31]} (was 1.5)"
    )
    # Non-dot ROI pixels are essentially unchanged
    np.testing.assert_allclose(
        out[0, 22, 22], stack[0, 22, 22], atol=0.05
    )
    # Outside ROI is unchanged (cv2.inpaint quantization tolerance ~1e-5)
    np.testing.assert_allclose(out[0, 5, 5], stack[0, 5, 5], atol=1e-4)


def test_fixed_pattern_threshold_zero_disables() -> None:
    """With threshold_sigma=0, check subtraction at the sampled bright pixel."""
    H, W = 16, 16
    rng = np.random.default_rng(7)
    background = 1.0 + rng.normal(0, 0.01, size=(H, W)).astype(np.float32)
    background[7:10, 7:10] += 0.3  # contamination
    stack = np.stack([background] * 5, axis=0)
    step = FixedPatternRemovalStep(
        roi_x=5, roi_y=5, roi_width=8, roi_height=8,
        mode="subtract", threshold_sigma=0.0,
    )
    out = step.apply(stack, ctx={})
    # Check the sampled bright pixel with thresholding disabled
    assert out[0, 8, 8] < background[8, 8]
    assert out[0, 6, 6] != background[6, 6]


# ============================================================
# CLAHEStep
# ============================================================

def _make_low_contrast_frame(H: int = 128, W: int = 128) -> np.ndarray:
    """Return two sinusoidal patterns around 0.5 with amplitudes 0.03 and 0.02.
    """
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = (
        0.5
        + 0.03 * np.sin(2.0 * np.pi * xx / 16.0)
        + 0.02 * np.cos(2.0 * np.pi * yy / 11.0)
    )
    return img.astype(np.float32)


def test_clahe_expands_low_contrast_dynamic_range() -> None:
    """The dynamic range of a narrow-band image is expanded relative to the
    common range [0,1]."""
    img = _make_low_contrast_frame()
    step = CLAHEStep(clip_limit=2.0, tile_grid=4)
    out = step.apply(img, ctx={"clahe_range": (0.0, 1.0)})
    assert out.dtype == np.float32
    assert out.shape == img.shape
    in_spread = float(img.max() - img.min())
    out_spread = float(out.max() - out.min())
    # Require the output intensity span to exceed 1.5 times the input span
    assert out_spread > 1.5 * in_spread
    # But it does not go outside the quantization range
    assert out.min() >= 0.0 - 1e-6
    assert out.max() <= 1.0 + 1e-6


def test_clahe_per_frame_fallback_increases_seeded_image_std() -> None:
    """Check that output standard deviation exceeds 1.3 times the input value
    and output values remain within the input range."""
    rng = np.random.default_rng(seed=20260612)
    # A centrally-concentrated (Gaussian) texture
    img = (0.5 + 0.05 * rng.normal(size=(128, 128))).astype(np.float32)
    step = CLAHEStep(clip_limit=4.0, tile_grid=4)
    out = step.apply(img, ctx={})
    assert float(out.std()) > 1.3 * float(img.std())
    assert out.min() >= img.min() - 1e-6
    assert out.max() <= img.max() + 1e-6


def test_clahe_higher_clip_limit_increases_synthetic_image_std() -> None:
    """Compare clip_limit values 0.5 and 8.0 on the same synthetic image.
    Require the latter standard deviation to exceed 1.2 times the former.
    """
    img = _make_low_contrast_frame()
    ctx = {"clahe_range": (0.0, 1.0)}
    out_weak = CLAHEStep(clip_limit=0.5, tile_grid=4).apply(img, dict(ctx))
    out_strong = CLAHEStep(clip_limit=8.0, tile_grid=4).apply(img, dict(ctx))
    assert float(out_strong.std()) > 1.2 * float(out_weak.std())


def test_clahe_stack_uses_common_range() -> None:
    """For a 3D input, the min/max of the whole stack is used as the common
    range.

    Compare stack processing with explicit shared-range frame processing,
    and check mean brightness ordering for these two synthetic frames.
    """
    f_dark = (_make_low_contrast_frame() - 0.3).astype(np.float32)   # ~0.2 band
    f_bright = (_make_low_contrast_frame() + 0.3).astype(np.float32)  # ~0.8 band
    stack = np.stack([f_dark, f_bright], axis=0)
    step = CLAHEStep(clip_limit=2.0, tile_grid=4)

    out_stack = step.apply(stack, ctx={})

    # This matches per-frame application where the whole-stack min/max is passed explicitly via ctx
    lo, hi = float(stack.min()), float(stack.max())
    out_dark = step.apply(f_dark, ctx={"clahe_range": (lo, hi)})
    out_bright = step.apply(f_bright, ctx={"clahe_range": (lo, hi)})
    np.testing.assert_allclose(out_stack[0], out_dark, atol=1e-6)
    np.testing.assert_allclose(out_stack[1], out_bright, atol=1e-6)

    # It does not match applying the per-frame-only range (= the common range is taking effect)
    out_dark_solo = step.apply(f_dark, ctx={})
    assert not np.allclose(out_stack[0], out_dark_solo, atol=1e-3)

    # The brightness ordering is preserved (the dark frame stays dark)
    assert float(out_stack[0].mean()) < float(out_stack[1].mean())


def test_clahe_ctx_range_overrides_stack_range() -> None:
    """Even for a 3D input, ctx["clahe_range"] takes priority if present
    (consistency with streaming)."""
    stack = np.stack([_make_low_contrast_frame()] * 2, axis=0)
    step = CLAHEStep(clip_limit=2.0, tile_grid=4)
    out_ctx = step.apply(stack, ctx={"clahe_range": (0.0, 1.0)})
    out_auto = step.apply(stack, ctx={})
    # The result differs between the stack's own range (~0.45-0.55) and [0,1]
    assert not np.allclose(out_ctx, out_auto, atol=1e-3)


def test_clahe_constant_frame_passthrough() -> None:
    """A uniform image (degenerate range) is returned unchanged."""
    img = np.full((32, 32), 0.7, dtype=np.float32)
    out = CLAHEStep().apply(img, ctx={})
    np.testing.assert_array_equal(out, img)


def test_clahe_invalid_params_raise() -> None:
    img = np.ones((8, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="clip_limit"):
        CLAHEStep(clip_limit=0.0).apply(img, ctx={})
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="clip_limit"):
            CLAHEStep(clip_limit=bad).apply(img, ctx={})
    with pytest.raises(ValueError, match="tile_grid"):
        CLAHEStep(tile_grid=0).apply(img, ctx={})


def test_clahe_roundtrip_dict() -> None:
    s = CLAHEStep(clip_limit=3.5, tile_grid=12)
    s2 = CLAHEStep.from_dict(s.to_dict())
    assert s2.clip_limit == 3.5
    assert s2.tile_grid == 12
    assert s2.enabled is True


# ============================================================
# TemporalSpikeRemovalStep: brightness term stops at 0 (1.28.1)
# ============================================================

def _spike_reference_old_formula(stack: np.ndarray, step) -> tuple:
    """The 1.28.0 formula th = base + floor(med / div), written out directly."""
    s = stack.astype(np.float32)
    out = s.copy()
    replaced = 0
    for t in range(1, s.shape[0] - 1):
        p, c, n = s[t - 1], s[t], s[t + 1]
        med = step._spatial_median(c)
        th = np.float32(step.base_offset) + np.floor(med / np.float32(step.median_divisor))
        bright = (c - med > th) & (c - p > th) & (c - n > th)
        dark = (med - c > th) & (p - c > th) & (n - c > th)
        mask = {"bright": bright, "dark": dark, "both": bright | dark}[step.polarity]
        out[t] = np.where(mask, med, c).astype(np.float32)
        replaced += int(np.count_nonzero(mask))
    return out, replaced


def _static_speckle(shape, amplitude, seed):
    rng = np.random.default_rng(seed)
    field = cv2.GaussianBlur(rng.normal(size=shape).astype(np.float32), (0, 0), 2.0)
    field = field / np.float32(np.max(np.abs(field)))
    return (field * np.float32(amplitude)).astype(np.float32)


def _noisy_frames(base: np.ndarray, n: int, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack(
        [base + rng.normal(0.0, sigma, base.shape).astype(np.float32) for _ in range(n)]
    ).astype(np.float32)


def _count_replaced(step, stack: np.ndarray) -> tuple:
    out = step.apply(stack, {})
    return out, int(np.count_nonzero(out != stack.astype(np.float32)))


def test_temporal_spike_integer_counts_match_previous_formula() -> None:
    from src.preprocess.steps import TemporalSpikeRemovalStep

    rng = np.random.default_rng(3)
    base = rng.integers(200, 900, size=(64, 72)).astype(np.float32)
    frames = np.stack([base + rng.integers(0, 6, size=base.shape) for _ in range(5)])
    for t, y, x, delta in ((1, 10, 10, 2000), (2, 20, 30, 2500), (3, 40, 50, -5000), (2, 50, 12, -5000)):
        frames[t, y, x] = max(0.0, float(frames[t, y, x]) + delta)
    frames = frames.astype(np.uint16)
    for polarity in ("bright", "dark", "both"):
        step = TemporalSpikeRemovalStep(polarity=polarity)
        expected, n_old = _spike_reference_old_formula(frames, step)
        out = step.apply(frames, {})
        assert np.array_equal(out, expected), polarity
        assert n_old > 0, polarity


def test_temporal_spike_zero_centered_values_replace_nothing() -> None:
    from src.preprocess.steps import TemporalSpikeRemovalStep

    base = _static_speckle((128, 128), 0.3, seed=7)
    frames = _noisy_frames(base, 5, 0.005, seed=8)
    step = TemporalSpikeRemovalStep(base_offset=0.05, polarity="bright")
    out, replaced = _count_replaced(step, frames)
    assert replaced == 0
    assert np.array_equal(out, frames)
    # The previous formula replaced thousands of pixels where the median is negative.
    _, n_old = _spike_reference_old_formula(frames, step)
    assert n_old > 1000


def test_temporal_spike_zero_centered_values_replace_single_frame_points() -> None:
    from src.preprocess.steps import TemporalSpikeRemovalStep

    base = _static_speckle((128, 128), 0.3, seed=7)
    frames = _noisy_frames(base, 5, 0.005, seed=8)
    # Ten points where the speckle is clearly positive and ten where it is negative,
    # at least 4 px apart and away from the border.
    ys, xs = np.mgrid[6:122:4, 6:122:4]
    candidates = list(zip(ys.ravel().tolist(), xs.ravel().tolist()))
    pos = [(y, x) for y, x in candidates if base[y, x] > 0.08][:10]
    neg = [(y, x) for y, x in candidates if base[y, x] < -0.08][:10]
    assert len(pos) == 10 and len(neg) == 10
    spiked = frames.copy()
    for y, x in pos + neg:
        spiked[2, y, x] += np.float32(0.5)
    step = TemporalSpikeRemovalStep(base_offset=0.05, polarity="bright")
    out = step.apply(spiked, {})
    changed = out != spiked
    assert int(np.count_nonzero(changed)) == 20
    for y, x in pos + neg:
        assert changed[2, y, x], (y, x)


def test_temporal_spike_unit_range_values_replace_one_point() -> None:
    from src.preprocess.steps import TemporalSpikeRemovalStep

    base = (np.float32(0.5) + _static_speckle((96, 96), 0.3, seed=21)).astype(np.float32)
    frames = _noisy_frames(base, 5, 0.005, seed=22)
    frames[2, 40, 50] += np.float32(0.5)
    out = TemporalSpikeRemovalStep(base_offset=0.05, polarity="bright").apply(frames, {})
    changed = out != frames
    assert int(np.count_nonzero(changed)) == 1
    assert changed[2, 40, 50]
