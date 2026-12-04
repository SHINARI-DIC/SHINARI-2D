"""The GPU worker's IC-GN reference pipeline must reproduce the product CPU IC-GN.

CPU-only tests: the worker's OpenCV ZNCC matcher gives the same integer peaks
as the product, and ``icgn_reference`` refines them with the same rules as
``OpenCVBackend._icgn_refine`` / ``_icgn_seed_retry_pass``.  Accepted sets must
match exactly; displacements stored with the product's rounding (float64
difference, then float32) must match to the last bit except for rare float64
round-off flips; affine gradients and ZNCC must agree to round-off.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest
from scipy import ndimage

from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend
from src.gpu_worker.shinari_gpu_zncc import icgn_reference as ref
from src.gpu_worker.shinari_gpu_zncc.contracts import CompactZNCCResult, ZNCCGeometry
from src.gpu_worker.shinari_gpu_zncc.cpu_backend import OpenCVCPUZNCCMatcher


def _speckle(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = cv2.GaussianBlur(rng.normal(115.0, 34.0, (size, size)), (0, 0), 0.8)
    return np.clip(np.rint(raw), 0, 255).astype(np.uint8)


def _warp(image: np.ndarray, shift, affine=(0.0, 0.0, 0.0, 0.0)) -> np.ndarray:
    a = np.float32([[1.0 + affine[0], affine[1], shift[0]], [affine[2], 1.0 + affine[3], shift[1]]])
    return cv2.warpAffine(image, a, image.shape[::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def _params(subset, search, interp, seed_retry, step=8):
    return DICParameters(
        method="TplMatch", subset_size=subset, step_size=step, search_range=search,
        update_reference=False, subpixel_method="icgn", icgn_interp=interp,
        icgn_fallback="nan", icgn_seed_retry=seed_retry, n_workers=1, use_gpu=False,
        strain_source="icgn_affine" if seed_retry else "grid",
    )


def _run_both(reference, current, params, backend="opencv"):
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, (0, 0) + reference.shape[::-1])
        centers = engine._backend._poi0.copy()
        cpu = engine.process_frame(current)
        reference = np.array(engine._backend._ref, copy=True)
        current = np.array(engine._backend.prepare_matching_frame(current), copy=True)
    finally:
        engine.close()
    geometry = ZNCCGeometry(params.subset_size, params.search_range)
    with OpenCVCPUZNCCMatcher(reference, centers, geometry, n_workers=1) as matcher:
        compact = matcher.match(current)
    tx = np.rint(centers[:, 0]).astype(np.int64)
    ty = np.rint(centers[:, 1]).astype(np.int64)
    pre = ref.prepare_reference(reference, tx, ty, params.subset_size)
    prepared = ref.prepare_current(current, params.icgn_interp, backend=backend)
    settings = ref.ICGNSettings(
        interpolation=params.icgn_interp, max_iter=params.icgn_max_iter,
        conv_tol=params.icgn_conv_tol, reject_zncc=params.icgn_reject_zncc,
        seed_retry=params.icgn_seed_retry, seed_retry_max_dev=params.icgn_seed_retry_max_dev,
    )
    result = ref.run_fixed_reference_icgn(
        compact, geometry, centers.astype(np.float64), pre, prepared, reference.shape,
        settings, backend=backend,
    )
    rows = ref.rows_from_result(result, centers.astype(np.float64), tx, ty)
    return cpu, centers, result, rows


def _stored_uv(rows, centers, accepted):
    uv = np.full((len(centers), 2), np.nan, dtype=np.float32)
    uv[accepted, 0] = (rows[accepted, 3] - centers[accepted, 0].astype(np.float64)).astype(np.float32)
    uv[accepted, 1] = (rows[accepted, 4] - centers[accepted, 1].astype(np.float64)).astype(np.float32)
    return uv


def _bits_differ(actual, expected) -> int:
    a = np.ascontiguousarray(actual)
    b = np.ascontiguousarray(expected)
    assert a.dtype == np.float64 and b.dtype == np.float64 and a.shape == b.shape
    return int(np.count_nonzero(a.view(np.uint64) != b.view(np.uint64)))


def _speckle_float32(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = cv2.GaussianBlur(rng.normal(115.0, 34.0, (size, size)), (0, 0), 0.8)
    return ((raw - 115.0) / 34.0).astype(np.float32)


@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
@pytest.mark.parametrize("seed_retry", [False, True])
def test_reference_pipeline_reproduces_product_icgn(interp, seed_retry):
    reference = _speckle(256, 5)
    current = _warp(reference, (0.37, -0.21))
    params = _params(21, 12, interp, seed_retry)
    cpu, centers, result, rows = _run_both(reference, current, params)
    accepted = result.accepted
    cpu_uv = cpu.displacements.reshape(-1, 2)
    cpu_accepted = np.all(np.isfinite(cpu_uv), axis=1)
    assert accepted.sum() > 800
    np.testing.assert_array_equal(accepted, cpu_accepted)
    uv = _stored_uv(rows, centers, accepted)
    delta = np.max(np.abs(cpu_uv[accepted].astype(float) - uv[accepted].astype(float)), axis=1)
    # Round-off level differences (Gauss-Jordan vs LAPACK inverse) can flip a
    # float32 rounding at a few points; never more than one ulp at 256 px.
    assert delta.max() <= 2.0 * np.spacing(np.float32(256.0))
    assert np.mean(delta == 0.0) > 0.98
    zncc = cpu.correlation.ravel()
    assert np.max(np.abs(zncc[accepted] - rows[accepted, 5])) < 1e-6
    if seed_retry:
        affine = np.column_stack([
            cpu.affine_dudx.ravel(), cpu.affine_dudy.ravel(),
            cpu.affine_dvdx.ravel(), cpu.affine_dvdy.ravel(),
        ])
        assert np.max(np.abs(affine[accepted] - rows[accepted, 6:10])) < 1e-10


def test_reference_pipeline_matches_cpu_with_rejections_and_affine_motion():
    reference = _speckle(256, 9)
    current = _warp(reference, (2.6, -3.4), affine=(0.004, 0.002, -0.001, -0.003))
    params = _params(17, 50, "bspline5", True)
    cpu, centers, result, rows = _run_both(reference, current, params)
    cpu_uv = cpu.displacements.reshape(-1, 2)
    cpu_accepted = np.all(np.isfinite(cpu_uv), axis=1)
    np.testing.assert_array_equal(result.accepted, cpu_accepted)
    assert cpu_accepted.sum() < cpu_accepted.size  # some LOW_ZNCC rejections occur
    uv = _stored_uv(rows, centers, result.accepted)
    delta = np.max(np.abs(cpu_uv[cpu_accepted].astype(float) - uv[cpu_accepted].astype(float)), axis=1)
    assert delta.max() <= 2.0 * np.spacing(np.float32(256.0))
    # Rejected rows carry NaN values and a rejection status.
    rejected = ~result.accepted
    assert np.all(np.isnan(rows[rejected, 1:10]))
    assert np.all(rows[rejected, 10] >= 2)
    assert np.array_equal(rows[:, 0], np.arange(len(centers)))


def test_search_boundary_mask_matches_cpu_rule():
    reference = _speckle(160, 3)
    current = np.roll(reference, 4, axis=1)  # pushes some peaks onto the search edge
    geometry = ZNCCGeometry(15, 4)
    half, sr = geometry.half, geometry.search_range
    centers = np.asarray([[x, y] for y in range(half, 160 - half, 12) for x in range(half, 160 - half, 12)], dtype=np.float64)
    with OpenCVCPUZNCCMatcher(reference, centers, geometry, n_workers=1) as matcher:
        compact = matcher.match(current)
    tx = np.rint(centers[:, 0]).astype(np.int64)
    ty = np.rint(centers[:, 1]).astype(np.int64)
    mask = ref.search_boundary_mask(compact, geometry, tx, ty, reference.shape)
    expected = np.zeros(len(centers), dtype=bool)
    H, W = reference.shape
    for i in range(len(centers)):
        x, y = int(tx[i]), int(ty[i])
        sx0, sy0 = max(0, x - half - sr), max(0, y - half - sr)
        patch = current[sy0:min(H, y + half + sr + 1), sx0:min(W, x + half + sr + 1)]
        tmpl = reference[y - half:y + half + 1, x - half:x + half + 1]
        res = cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)
        _, _, _, loc = cv2.minMaxLoc(res)
        expected[i] = OpenCVBackend._peak_on_response_boundary(
            res, loc,
            image_clipped_left=(x - half - sr < 0), image_clipped_right=(x + half + sr + 1 > W),
            image_clipped_top=(y - half - sr < 0), image_clipped_bottom=(y + half + sr + 1 > H),
        )
    np.testing.assert_array_equal(mask, expected)
    assert expected.any() and not expected.all()


def test_grid_shape_and_flat_reference_status():
    xs = np.arange(10, 90, 8, dtype=np.float64)
    ys = np.arange(12, 70, 8, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)
    centers = np.column_stack([xx.ravel(), yy.ravel()])
    assert ref.grid_shape_from_centers(centers) == (ys.size, xs.size)
    with pytest.raises(ValueError):
        ref.grid_shape_from_centers(centers[::-1])
    flat = np.full((64, 64), 100, dtype=np.uint8)
    pre = ref.prepare_reference(flat, np.asarray([20, 2]), np.asarray([20, 20]), 9)
    assert pre.status[0] == ref.STATUS_REFERENCE_SINGULAR
    assert pre.status[1] == ref.STATUS_REFERENCE_OUT_OF_BOUNDS
    assert not pre.usable.any()


def test_gauss_jordan_inverse_matches_lapack():
    rng = np.random.default_rng(11)
    a = rng.normal(size=(50, 6, 6))
    h = np.einsum("nij,nkj->nik", a, a) + 1e-3 * np.eye(6)
    inv, singular = ref._gauss_jordan_inverse(h)
    assert not singular.any()
    np.testing.assert_allclose(inv, np.linalg.inv(h), rtol=1e-9, atol=1e-9)
    h[0, 0, 0] = 1e-9  # SSSIG gate
    inv, singular = ref._gauss_jordan_inverse(h)
    assert singular[0] and not singular[1:].any()


@pytest.mark.parametrize("backend_name", ["opencv", "emulation"])
@pytest.mark.parametrize("dtype,subset,search", [("uint8", 21, 12), ("float32", 9, 45)])
def test_reference_pipeline_bspline5_reproduces_product_icgn(backend_name, dtype, subset, search):
    reference = _speckle(256, 5) if dtype == "uint8" else _speckle_float32(256, 5)
    current = _warp(reference, (0.37, -0.21))
    params = _params(subset, search, "bspline5", True)
    cpu, centers, result, rows = _run_both(reference, current, params, backend_name)
    accepted = result.accepted
    cpu_uv = cpu.displacements.reshape(-1, 2)
    cpu_accepted = np.all(np.isfinite(cpu_uv), axis=1)
    assert accepted.sum() > 800
    np.testing.assert_array_equal(accepted, cpu_accepted)
    uv = _stored_uv(rows, centers, accepted)
    delta = np.max(np.abs(cpu_uv[accepted].astype(float) - uv[accepted].astype(float)), axis=1)
    assert delta.max() <= 2.0 * np.spacing(np.float32(256.0))
    assert np.mean(delta == 0.0) > 0.98
    assert np.max(np.abs(cpu.correlation.ravel()[accepted] - rows[accepted, 5])) < 1e-6
    affine = np.column_stack([
        cpu.affine_dudx.ravel(), cpu.affine_dudy.ravel(),
        cpu.affine_dvdx.ravel(), cpu.affine_dvdy.ravel(),
    ])
    assert np.max(np.abs(affine[accepted] - rows[accepted, 6:10])) < 1e-10


def test_prepare_current_and_sample_points_dispatch_bspline5():
    assert ref.INTERPOLATIONS[-1] == "bspline5" and "bspline3" in ref.INTERPOLATIONS
    assert ref.BSPLINE_INTERPOLATIONS == {
        "bspline3": (3, "bspline3_prefilter", "bspline3_sample"),
        "bspline5": (5, "bspline5_prefilter", "bspline5_sample"),
    }
    image = _speckle(64, 3)
    by_emulation = ref.prepare_current(image, "bspline5", backend="emulation")
    by_scipy = ref.prepare_current(image, "bspline5", backend="opencv")
    assert by_emulation.dtype == np.float64 and by_emulation.flags["C_CONTIGUOUS"]
    assert _bits_differ(by_emulation, by_scipy) == 0
    assert _bits_differ(by_emulation, ndimage.spline_filter(image.astype(np.float64), order=5, mode="mirror")) == 0
    rng = np.random.default_rng(4)
    x = rng.uniform(0.0, 63.0, 5000)
    y = rng.uniform(0.0, 63.0, 5000)
    a = ref.sample_points(by_emulation, x, y, "bspline5", backend="emulation")
    b = ref.sample_points(by_emulation, x, y, "bspline5", backend="opencv")
    assert _bits_differ(a, b) == 0
    assert ref.sample_points(by_emulation, np.empty(0), np.empty(0), "bspline5").shape == (0,)
    bad = image.astype(np.float32)
    bad[3, 4] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ref.prepare_current(bad, "bspline5")
    assert ref.ICGNSettings("bspline5").interpolation == "bspline5"
