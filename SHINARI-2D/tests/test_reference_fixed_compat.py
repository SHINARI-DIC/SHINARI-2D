"""Reference bias correction stays local to reference-changing peak fits."""

import cv2
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend


def _texture():
    return gaussian_filter(
        np.random.default_rng(20261020).normal(size=(96, 112)), 1.2
    ).astype(np.float32)


def _forbid_calibration(*args, **kwargs):
    raise AssertionError("reference bias calibration reached an unchanged route")


@pytest.mark.parametrize("method", ["parabola", "gaussian", "icgn"])
@pytest.mark.parametrize("global_motion", [False, True])
def test_fixed_and_global_motion_routes_do_not_calibrate(
    method, global_motion, monkeypatch
):
    """Fixed templates keep their established estimator, including GMC."""
    monkeypatch.setattr(
        OpenCVBackend, "_reference_peak_maps", staticmethod(_forbid_calibration)
    )
    reference = _texture()
    params = DICParameters(
        subset_size=17, step_size=12, search_range=8,
        subpixel_method=method, global_motion_comp=global_motion,
        icgn_interp="bspline5", n_workers=1, extra={"intensity_mode": "native"},
    )
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, roi=(25, 25, 55, 43))
        for displacement in (0.0, 0.08):
            transform = np.array(
                [[1., 0., displacement], [0., 1., -displacement/2]], np.float64
            )
            current = cv2.warpAffine(
                reference, transform, reference.shape[::-1],
                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101,
            )
            kwargs = {"global_motion_transform": transform} if global_motion else {}
            result = engine.process_frame(current, **kwargs)
            assert np.isfinite(result.displacements).all()
    finally:
        engine.close()


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_adaptive_peak_fits_keep_existing_zero_correction_only(method):
    """The withdrawn adaptive response calibration must not be reintroduced."""
    # _reference_peak_maps remains available: adaptive keeps the existing
    # zero-position correction introduced before this sequential-only fix.
    reference = _texture()
    params = DICParameters(
        subset_size=17, step_size=12, search_range=8,
        subpixel_method=method, adaptive_reference=True, n_workers=1,
        extra={"intensity_mode": "native"},
    )
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, roi=(25, 25, 55, 43))
        for displacement in (0.0, 0.08):
            current = cv2.warpAffine(
                reference,
                np.float64([[1, 0, displacement], [0, 1, -displacement/2]]),
                reference.shape[::-1],
                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101,
            )
            result = engine.process_frame(current)
            assert np.isfinite(result.displacements).all()
            assert np.isfinite(result.correlation).all()
    finally:
        engine.close()


def test_accepted_sequential_icgn_keeps_affine_material_transport(monkeypatch):
    """A successful affine solve must never get a three-point bias applied."""
    monkeypatch.setattr(
        OpenCVBackend, "_reference_peak_maps", staticmethod(_forbid_calibration)
    )
    accepted = (0.13, -0.07, 0.02, 0.01, -0.03, 0.015, 0.99, True)
    monkeypatch.setattr(
        OpenCVBackend, "_icgn_refine", staticmethod(lambda *_a, **_k: accepted)
    )
    ref = _texture()
    point = (55.3, 48.2)
    args = (
        0, *point, *point, ref, ref, 8, 17, 8, *ref.shape, "icgn", ref,
        (20, 0.01, 0.5, "bspline5", "parabola"),
    )
    legacy = OpenCVBackend._tplmatch_one(*args)
    corrected = OpenCVBackend._tplmatch_one(*args, correct_reference_bias=True)
    assert legacy == corrected
    u, v, ux, uy, vx, vy, _, _ = accepted
    ox, oy = point[0] - round(point[0]), point[1] - round(point[1])
    np.testing.assert_allclose(
        corrected[1:3], (u + ux*ox + uy*oy, v + vx*ox + vy*oy), atol=1e-13,
    )


@pytest.mark.parametrize("center", [(55, 48), (8, 8), (103, 87)])
def test_rejected_icgn_parabola_fallback_removes_static_bias(center, monkeypatch):
    """Fallback is a real peak fit and needs the same correction at edges."""
    monkeypatch.setattr(
        OpenCVBackend, "_icgn_refine",
        staticmethod(lambda *_a, **_k: (0., 0., 0., 0., 0., 0., 0., False)),
    )
    ref = _texture()
    args = (0, *center, *center, ref, ref, 8, 17, 8, *ref.shape)
    fallback = OpenCVBackend._tplmatch_one(
        *args, "icgn", ref, (20, 0.01, 0.5, "bspline5", "parabola"),
        correct_reference_bias=True,
    )
    direct = OpenCVBackend._tplmatch_one(
        *args, "parabola", correct_reference_bias=True,
    )
    assert fallback == direct
    assert fallback[1:3] == (0., 0.)
    assert fallback[3:5] == tuple(center)


@pytest.mark.parametrize("reference_center,current_center", [
    ((8, 48), (55, 48)),       # old template touches left image edge
    ((55, 48), (103, 48)),    # current template reaches right image edge
    ((8, 8), (103, 87)),      # both images have corner-bound templates
])
@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_edge_and_interior_maps_use_the_same_template(
    reference_center, current_center, method
):
    """Moving identical pixels to an edge cannot introduce a fractional shift."""
    ref = _texture()
    tx, ty = reference_center
    cx, cy = current_center
    template = ref[ty-8:ty+9, tx-8:tx+9].copy()
    current = np.zeros_like(ref)
    current[cy-8:cy+9, cx-8:cx+9] = template
    self_maps = OpenCVBackend._reference_peak_maps(template, ref, tx, ty)
    actual = OpenCVBackend._reference_corrected_offset(
        template, current, cx, cy, method, self_maps,
    )
    assert actual == (0., 0.)


@pytest.mark.parametrize("negative_side", ["self", "current"])
def test_gaussian_fallback_uses_the_same_model_on_both_maps(negative_side, monkeypatch):
    """One non-positive neighbor switches both fits to the parabolic model."""
    positive = np.array([[.4, .7, .4], [.6, 1., .8], [.4, .5, .4]], np.float32)
    negative = positive.copy()
    negative[1, 0] = -.1
    self_map = negative if negative_side == "self" else positive
    current_map = negative if negative_side == "current" else positive
    maps = np.stack([self_map, self_map])
    original = OpenCVBackend._subpixel_offset
    expected = np.subtract(
        original(current_map, 1, 1, "parabola"),
        original(self_map, 1, 1, "parabola"),
    )
    monkeypatch.setattr(cv2, "matchTemplate", lambda *_a, **_k: current_map.copy())
    image = np.zeros((15, 15), np.float32)
    actual = OpenCVBackend._reference_corrected_offset(
        image[5:10, 5:10], image, 7, 7, "gaussian", maps,
    )
    np.testing.assert_array_equal(actual, expected)
