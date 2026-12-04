"""CUDA IC-GN backend checks (need CuPy and a CUDA device; skipped otherwise).

Run from the GPU worker environment, e.g.::

    set PYTHONPATH=<pytest location>
    %LOCALAPPDATA%\\SHINARI-2D\\gpu\\venv\\Scripts\\python.exe -m pytest --noconftest tests/test_gpu_icgn_cuda.py

``--noconftest`` is needed there because ``tests/conftest.py`` imports
PySide6, which the GPU worker environment does not have.

Every sampler of ``icgn_backend`` must be bit for bit identical to the NumPy
specification in ``remap_emulation`` (which is bit-identical to the product's
SciPy calls), the GPU B-spline prefilter must be bit-identical
to the emulated ``spline_filter``, and a whole IC-GN session must reproduce
``icgn_reference`` (statuses, iterations and the stored float32 values).
"""
from __future__ import annotations

import numpy as np
import pytest

try:
    import cupy as cp
except ModuleNotFoundError:  # CuPy is installed only in the separate GPU environment
    cp = None
    _SKIP_REASON = "CuPy is not installed in this environment"
else:  # pragma: no cover - depends on host
    try:
        _SKIP_REASON = "" if cp.cuda.runtime.getDeviceCount() >= 1 else "no CUDA device"
    except Exception:
        _SKIP_REASON = "CUDA runtime unavailable"

# The tests are marked instead of skipping the module while it is imported.
# Marked tests are still collected and reported as skipped, so pytest exits
# with 0 on a PC without a GPU.  Skipping the whole module collects nothing;
# pytest then exits with 5, which scripts/run_tests.ps1 counts as a failure.
pytestmark = pytest.mark.skipif(bool(_SKIP_REASON), reason=_SKIP_REASON or "CUDA device available")

from src.gpu_worker.shinari_gpu_zncc import icgn_backend as backend  # noqa: E402
from src.gpu_worker.shinari_gpu_zncc import icgn_reference as ref  # noqa: E402
from src.gpu_worker.shinari_gpu_zncc import remap_emulation as em  # noqa: E402
from src.gpu_worker.shinari_gpu_zncc.contracts import ZNCCGeometry  # noqa: E402
from src.gpu_worker.shinari_gpu_zncc.cpu_backend import OpenCVCPUZNCCMatcher  # noqa: E402


_WRAPPER = r"""
extern "C" __global__ void sample_many(
    const float* __restrict__ image, const double* __restrict__ coeffs,
    const int height, const int width, const double* __restrict__ xs,
    const double* __restrict__ ys, const int count, double* __restrict__ out)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    out[i] = sample_frame(image, coeffs, height, width, xs[i], ys[i]);
}
"""


def _sampler_kernel(interp: str):
    src = backend._STATUS_DEFINES + "#define THREADS 128\n"
    src += backend._SAMPLERS[interp] + _WRAPPER
    kernel = cp.RawKernel(src, "sample_many", options=("--std=c++14",))
    kernel.compile()
    return kernel


def _sample(kernel, image32, coeffs64, xs, ys):
    d_img = cp.asarray(np.ascontiguousarray(image32, dtype=np.float32))
    d_c = cp.asarray(np.ascontiguousarray(coeffs64, dtype=np.float64))
    d_x = cp.asarray(np.ascontiguousarray(xs, dtype=np.float64))
    d_y = cp.asarray(np.ascontiguousarray(ys, dtype=np.float64))
    n = int(xs.size)
    out = cp.empty(n, dtype=cp.float64)
    kernel(((n + 127) // 128,), (128,),
           (d_img, d_c, np.int32(image32.shape[0]), np.int32(image32.shape[1]),
            d_x, d_y, np.int32(n), out))
    return cp.asnumpy(out)


def _points(rng, h, w, n, margin=3.0):
    xs = rng.uniform(-margin, w - 1 + margin, n)
    ys = rng.uniform(-margin, h - 1 + margin, n)
    k = n // 10
    xs[:k] = np.floor(xs[:k]) + rng.integers(0, 64, k) / 64.0   # exact 1/64 ties
    ys[:k] = np.floor(ys[:k]) + rng.integers(0, 64, k) / 64.0
    xs[k:2 * k] = np.rint(xs[k:2 * k])                           # integer columns
    return xs, ys


def _speckle(size: int, seed: int) -> np.ndarray:
    import cv2
    rng = np.random.default_rng(seed)
    raw = cv2.GaussianBlur(rng.normal(115.0, 34.0, (size, size)), (0, 0), 0.8)
    return np.clip(np.rint(raw), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def float_image():
    rng = np.random.default_rng(11)
    return rng.uniform(0.0, 255.0, (61, 97)).astype(np.float32)






@pytest.mark.parametrize("shape", [(61, 97), (5, 7), (300, 200)])
def test_bspline3_prefilter_matches_emulation_bitwise(shape):
    rng = np.random.default_rng(shape[0])
    image = rng.uniform(0.0, 255.0, shape).astype(np.float32)
    want = em.bspline3_prefilter(image.astype(np.float64))
    cx = np.array([shape[1] // 2], dtype=np.int64)
    cy = np.array([shape[0] // 2], dtype=np.int64)
    subset = 5 if min(shape) < 20 else 21
    session = backend.FixedReferenceICGNSession(image, cx, cy, subset, ref.ICGNSettings("bspline3"))
    try:
        session.prepare_frame(image)
        got = cp.asnumpy(session.d_coeffs)
        assert session.last_prefilter_ms >= 0.0
    finally:
        session.close()
    assert got.shape == want.shape
    assert int(np.count_nonzero(got.view(np.uint64) != want.view(np.uint64))) == 0


def test_bspline3_sampler_matches_emulation_bitwise(float_image):
    rng = np.random.default_rng(9)
    coeffs = em.bspline3_prefilter(float_image.astype(np.float64))
    xs, ys = _points(rng, *float_image.shape, 200_000)
    got = _sample(_sampler_kernel("bspline3"), float_image, coeffs, xs, ys)
    want = em.bspline3_sample(coeffs, xs, ys)
    assert int(np.count_nonzero(got.view(np.uint64) != want.view(np.uint64))) == 0


def _grid(size, half, step):
    xs = np.arange(half, size - half, step, dtype=np.float64)
    return np.asarray([(x, y) for y in xs for x in xs], dtype=np.float64)


@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
@pytest.mark.parametrize("threads", [128, 256])
def test_session_reproduces_reference(interp, threads):
    import cv2
    reference = _speckle(256, 5)
    current = cv2.warpAffine(
        reference, np.float32([[1.004, 0.002, 2.6], [-0.001, 0.997, -3.4]]), (256, 256),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT,
    )
    centers = _grid(256, 8, 8)
    geometry = ZNCCGeometry(17, 50)
    with OpenCVCPUZNCCMatcher(reference, centers, geometry, n_workers=1) as matcher:
        compact = matcher.match(current)
    tx = np.rint(centers[:, 0]).astype(np.int64)
    ty = np.rint(centers[:, 1]).astype(np.int64)
    settings = ref.ICGNSettings(interpolation=interp, seed_retry=True)
    pre = ref.prepare_reference(reference, tx, ty, 17)
    prepared = ref.prepare_current(current, interp, backend="emulation")
    res_ref = ref.run_fixed_reference_icgn(
        compact, geometry, centers, pre, prepared, reference.shape, settings, backend="emulation",
    )
    session = backend.FixedReferenceICGNSession(
        reference, tx, ty, 17, settings, threads_per_block=threads,
    )
    try:
        handle = session.prepare_frame(current)
        res_gpu = ref.run_fixed_reference_icgn(
            compact, geometry, centers, session.precomp, handle, reference.shape, settings,
            refine=session.refine_batch,
        )
        assert session.last_kernel_ms > 0.0
    finally:
        session.close()
    np.testing.assert_array_equal(session.precomp.status, pre.status)
    np.testing.assert_array_equal(res_gpu.status, res_ref.status)
    np.testing.assert_array_equal(res_gpu.iterations, res_ref.iterations)
    assert res_ref.accepted.sum() < len(centers)  # rejections are exercised
    rows_ref = ref.rows_from_result(res_ref, centers, tx, ty)
    rows_gpu = ref.rows_from_result(res_gpu, centers, tx, ty)
    both = res_ref.accepted & res_gpu.accepted
    for col in (3, 4):
        stored_ref = (rows_ref[both, col] - centers[both, col - 3]).astype(np.float32)
        stored_gpu = (rows_gpu[both, col] - centers[both, col - 3]).astype(np.float32)
        np.testing.assert_array_equal(stored_ref.view(np.uint32), stored_gpu.view(np.uint32))
    np.testing.assert_allclose(rows_gpu[both, 5:10], rows_ref[both, 5:10], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
@pytest.mark.parametrize("all_missing", [False, True])
def test_session_matches_cpu_nonfinite_coefficient_fill(interp, all_missing):
    image = np.arange(64 * 64, dtype=np.float32).reshape(64, 64) / np.float32(7.)
    session = backend.FixedReferenceICGNSession(
        image, np.array([32]), np.array([32]), 21, ref.ICGNSettings(interp),
    )
    try:
        bad = image.copy()
        bad[3, 4], bad[61, 59] = np.nan, np.inf
        if all_missing:
            bad[:] = np.nan
        before = bad.tobytes()
        arr = bad.astype(np.float64)
        finite = np.isfinite(arr)
        fill = float(np.median(arr[finite])) if finite.any() else 0.0
        expected = getattr(em, interp + "_prefilter")(np.where(finite, arr, fill))
        session.prepare_frame(bad)
        actual = cp.asnumpy(session.d_coeffs)
        assert actual.tobytes() == expected.tobytes()
        assert bad.tobytes() == before
    finally:
        session.close()




# ---------------------------------------------------------------------------
# bspline5
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(61, 97), (5, 7), (300, 200), (800, 1280), (2048, 2048)])
def test_bspline5_prefilter_matches_emulation_bitwise(shape):
    rng = np.random.default_rng(shape[0])
    images = (
        rng.uniform(0.0, 255.0, shape).astype(np.float32),
        (2.6 + 0.4 * rng.random(shape)).astype(np.float32),
    )
    cx = np.array([shape[1] // 2], dtype=np.int64)
    cy = np.array([shape[0] // 2], dtype=np.int64)
    subset = 5 if min(shape) < 20 else 21
    for image in images:
        want = em.bspline5_prefilter(image.astype(np.float64))
        session = backend.FixedReferenceICGNSession(image, cx, cy, subset, ref.ICGNSettings("bspline5"))
        try:
            session.prepare_frame(image)
            got = cp.asnumpy(session.d_coeffs)
            assert session.last_prefilter_ms >= 0.0
        finally:
            session.close()
        assert got.shape == want.shape
        assert int(np.count_nonzero(got.view(np.uint64) != want.view(np.uint64))) == 0


@pytest.mark.parametrize("shape", [(61, 97), (5, 7), (2, 2), (1, 9)])
def test_bspline5_sampler_matches_emulation_bitwise(shape):
    rng = np.random.default_rng(9 + shape[0])
    image = rng.uniform(0.0, 255.0, shape).astype(np.float32)
    coeffs = em.bspline5_prefilter(image.astype(np.float64))
    xs, ys = _points(rng, *shape, 200_000)
    xs = np.concatenate([xs, rng.uniform(-3.0 * shape[1] - 5.0, 4.0 * shape[1] + 5.0, 20_000)])
    ys = np.concatenate([ys, rng.uniform(-3.0 * shape[0] - 5.0, 4.0 * shape[0] + 5.0, 20_000)])
    got = _sample(_sampler_kernel("bspline5"), image, coeffs, xs, ys)
    want = em.bspline5_sample(coeffs, xs, ys)
    assert int(np.count_nonzero(got.view(np.uint64) != want.view(np.uint64))) == 0


def _float32_pair():
    import cv2
    rng = np.random.default_rng(5)
    raw = cv2.GaussianBlur(rng.normal(115.0, 34.0, (256, 256)), (0, 0), 0.8)
    reference = ((raw - 115.0) / 34.0).astype(np.float32)
    current = cv2.warpAffine(
        reference, np.float32([[1.004, 0.002, 2.6], [-0.001, 0.997, -3.4]]), (256, 256),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT,
    )
    return reference, current


@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
@pytest.mark.parametrize("subset,search,step", [(9, 45, 8), (41, 20, 16)])
def test_session_reproduces_reference_float32(interp, subset, search, step):
    reference, current = _float32_pair()
    centers = _grid(256, subset // 2, step)
    geometry = ZNCCGeometry(subset, search)
    with OpenCVCPUZNCCMatcher(reference, centers, geometry, n_workers=1) as matcher:
        compact = matcher.match(current)
    tx = np.rint(centers[:, 0]).astype(np.int64)
    ty = np.rint(centers[:, 1]).astype(np.int64)
    settings = ref.ICGNSettings(interpolation=interp, seed_retry=True)
    pre = ref.prepare_reference(reference, tx, ty, subset)
    prepared = ref.prepare_current(current, interp, backend="emulation")
    res_ref = ref.run_fixed_reference_icgn(
        compact, geometry, centers, pre, prepared, reference.shape, settings, backend="emulation",
    )
    session = backend.FixedReferenceICGNSession(reference, tx, ty, subset, settings)
    try:
        handle = session.prepare_frame(current)
        res_gpu = ref.run_fixed_reference_icgn(
            compact, geometry, centers, session.precomp, handle, reference.shape, settings,
            refine=session.refine_batch,
        )
    finally:
        session.close()
    np.testing.assert_array_equal(session.precomp.status, pre.status)
    np.testing.assert_array_equal(res_gpu.status, res_ref.status)
    np.testing.assert_array_equal(res_gpu.iterations, res_ref.iterations)
    assert 0 < res_ref.accepted.sum() < len(centers)
    rows_ref = ref.rows_from_result(res_ref, centers, tx, ty)
    rows_gpu = ref.rows_from_result(res_gpu, centers, tx, ty)
    both = res_ref.accepted & res_gpu.accepted
    for col in (3, 4):
        stored_ref = (rows_ref[both, col] - centers[both, col - 3]).astype(np.float32)
        stored_gpu = (rows_gpu[both, col] - centers[both, col - 3]).astype(np.float32)
        np.testing.assert_array_equal(stored_ref.view(np.uint32), stored_gpu.view(np.uint32))
    np.testing.assert_allclose(rows_gpu[both, 5:10], rows_ref[both, 5:10], rtol=0.0, atol=1e-12)


def test_session_keeps_nonfinite_reference_validity_per_subset():
    image = _speckle(96, 17).astype(np.float32)
    image[0, 0] = np.inf  # outside both templates
    image[64, 64] = np.nan  # only the second template is singular
    centers = np.array([24, 64])
    expected = ref.prepare_reference(image, centers, centers, 21)
    session = backend.FixedReferenceICGNSession(
        image, centers, centers, 21, ref.ICGNSettings("bspline5"),
    )
    try:
        np.testing.assert_array_equal(session.precomp.status, expected.status)
        assert expected.usable.tolist() == [True, False]
    finally:
        session.close()


def test_bspline5_kernel_time_relative_to_bspline3():
    import cv2
    import statistics
    reference = _speckle(512, 5)
    current = cv2.warpAffine(
        reference, np.float32([[1.004, 0.002, 2.6], [-0.001, 0.997, -3.4]]), (512, 512),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT,
    )
    centers = _grid(512, 8, 4)
    geometry = ZNCCGeometry(17, 50)
    with OpenCVCPUZNCCMatcher(reference, centers, geometry, n_workers=1) as matcher:
        compact = matcher.match(current)
    tx = np.rint(centers[:, 0]).astype(np.int64)
    ty = np.rint(centers[:, 1]).astype(np.int64)
    kernel_ms = {}
    prefilter_ms = {}
    for interp in ("bspline3", "bspline5"):
        settings = ref.ICGNSettings(interpolation=interp, seed_retry=False)
        session = backend.FixedReferenceICGNSession(reference, tx, ty, 17, settings)
        try:
            samples = []
            for _ in range(4):
                handle = session.prepare_frame(current)
                ref.run_fixed_reference_icgn(
                    compact, geometry, centers, session.precomp, handle, reference.shape, settings,
                    refine=session.refine_batch,
                )
                samples.append((session.last_kernel_ms, session.last_prefilter_ms))
        finally:
            session.close()
        kernel_ms[interp] = statistics.median(s[0] for s in samples[1:])
        prefilter_ms[interp] = statistics.median(s[1] for s in samples[1:])
    print(f"bspline5_vs_bspline3 kernel_ms {kernel_ms} prefilter_ms {prefilter_ms} points {len(centers)}")
    assert kernel_ms["bspline5"] <= 4.0 * kernel_ms["bspline3"]


# ---------------------------------------------------------------------------
# IC-GN settings other than the defaults
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
def test_session_reproduces_reference_with_non_default_settings(interp):
    import cv2
    reference = _speckle(256, 5)
    current = cv2.warpAffine(
        reference, np.float32([[1.004, 0.002, 2.6], [-0.001, 0.997, -3.4]]), (256, 256),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT,
    )
    centers = _grid(256, 8, 8)
    geometry = ZNCCGeometry(17, 50)
    with OpenCVCPUZNCCMatcher(reference, centers, geometry, n_workers=1) as matcher:
        compact = matcher.match(current)
    tx = np.rint(centers[:, 0]).astype(np.int64)
    ty = np.rint(centers[:, 1]).astype(np.int64)
    settings = ref.ICGNSettings(
        interpolation=interp, max_iter=40, conv_tol=1.0e-3, reject_zncc=0.8, seed_retry=True,
    )
    pre = ref.prepare_reference(reference, tx, ty, 17)
    prepared = ref.prepare_current(current, interp, backend="emulation")
    res_ref = ref.run_fixed_reference_icgn(
        compact, geometry, centers, pre, prepared, reference.shape, settings, backend="emulation",
    )
    session = backend.FixedReferenceICGNSession(
        reference, tx, ty, 17, settings, threads_per_block=128,
    )
    try:
        handle = session.prepare_frame(current)
        res_gpu = ref.run_fixed_reference_icgn(
            compact, geometry, centers, session.precomp, handle, reference.shape, settings,
            refine=session.refine_batch,
        )
    finally:
        session.close()
    np.testing.assert_array_equal(res_gpu.status, res_ref.status)
    np.testing.assert_array_equal(res_gpu.iterations, res_ref.iterations)
    assert 0 < res_ref.accepted.sum() < len(centers)
    rows_ref = ref.rows_from_result(res_ref, centers, tx, ty)
    rows_gpu = ref.rows_from_result(res_gpu, centers, tx, ty)
    both = res_ref.accepted & res_gpu.accepted
    for col in (3, 4):
        stored_ref = (rows_ref[both, col] - centers[both, col - 3]).astype(np.float32)
        stored_gpu = (rows_gpu[both, col] - centers[both, col - 3]).astype(np.float32)
        np.testing.assert_array_equal(stored_ref.view(np.uint32), stored_gpu.view(np.uint32))
    np.testing.assert_allclose(rows_gpu[both, 5:10], rows_ref[both, 5:10], rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Quadratic shape function
# ---------------------------------------------------------------------------
QUADRATIC_SECOND = (4.0e-4, -2.0e-4, 3.0e-4, -3.0e-4, 2.0e-4, -4.0e-4)


def _curved(image, shift, second=QUADRATIC_SECOND):
    """``image`` moved by ``shift`` plus a quadratic field about the image centre.

    OpenCV's cubic resampling: the GPU environment, where these tests run, has
    no SciPy. Only the curvature matters here, not the resampling accuracy.
    """
    import cv2
    h, w = image.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    c = (w - 1) / 2.0
    x, y = xx.copy(), yy.copy()
    for _ in range(50):
        dx, dy = x - c, y - c
        u = shift[0] + .5 * second[0] * dx * dx + second[1] * dx * dy + .5 * second[2] * dy * dy
        v = shift[1] + .5 * second[3] * dx * dx + second[4] * dx * dy + .5 * second[5] * dy * dy
        x, y = xx - u, yy - v
    return cv2.remap(image, x.astype(np.float32), y.astype(np.float32), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT_101)


def _template_block(image, centers, subset):
    """The engine's ``OpenCVBackend._reference_template_block`` for interior subsets.

    The GPU environment has no product engine. Templates, the four rings just
    outside them (left and right columns, rows above and below) and the border
    bits, which are all zero for these subsets. tests/test_gpu_icgn_quadratic.py
    checks this copy against the engine.
    """
    half = subset // 2
    n = len(centers)
    templates = np.zeros((n, subset, subset), dtype=np.float32)
    rings = np.zeros((n, 4, subset), dtype=np.float32)
    edges = np.zeros(n, dtype=np.uint8)
    for i, (x, y) in enumerate(centers):
        tx, ty = int(round(x)), int(round(y))
        x0, y0, x1, y1 = tx - half, ty - half, tx + half, ty + half
        assert x0 >= 1 and y0 >= 1 and x1 + 1 < image.shape[1] and y1 + 1 < image.shape[0]
        templates[i] = image[y0:y1 + 1, x0:x1 + 1]
        rings[i, 0] = image[y0:y1 + 1, x0 - 1]
        rings[i, 1] = image[y0:y1 + 1, x1 + 1]
        rings[i, 2] = image[y0 - 1, x0:x1 + 1]
        rings[i, 3] = image[y1 + 1, x0:x1 + 1]
    return templates, rings, edges


def _compare_quadratic(res_gpu, res_ref, centers, tx, ty, half):
    """CUDA against the NumPy reference, exactly on the points that converged.

    A point that stops at the iteration limit, or diverges until it is rejected,
    amplifies the different order of the block sums (the reference sums with
    NumPy) about fourfold per iteration. On the WS (2026-11-11, subset 9,
    bspline3) such points differed by up to 2e-12 after 20 iterations and one
    diverging point ended as LOW_ZNCC on CUDA but WARP_OUT_OF_BOUNDS in the
    reference. The product CPU differs from the reference there by the same
    amount (2.6e-12, and one accept decision, on the same inputs), so these
    points are not compared. Converged points agree to about 1e-14; on them the
    statuses, iteration counts and values are compared with the affine limits.
    """
    converged = res_ref.status == ref.STATUS_ACCEPTED_CONVERGED
    np.testing.assert_array_equal(res_gpu.status == ref.STATUS_ACCEPTED_CONVERGED, converged)
    assert converged.any()
    np.testing.assert_array_equal(res_gpu.iterations[converged], res_ref.iterations[converged])
    rows_ref = ref.rows_from_result(res_ref, centers, tx, ty)
    rows_gpu = ref.rows_from_result(res_gpu, centers, tx, ty)
    both = converged
    for col in (3, 4):
        stored_ref = (rows_ref[both, col] - centers[both, col - 3]).astype(np.float32)
        stored_gpu = (rows_gpu[both, col] - centers[both, col - 3]).astype(np.float32)
        np.testing.assert_array_equal(stored_ref.view(np.uint32), stored_gpu.view(np.uint32))
    np.testing.assert_allclose(rows_gpu[both, 5:10], rows_ref[both, 5:10], rtol=0.0, atol=1e-12)
    # Second derivatives: the gradient tolerance applied to h times them.
    assert res_gpu.p.shape == res_ref.p.shape == (len(centers), 12)
    np.testing.assert_allclose(res_gpu.p[both, 6:12], res_ref.p[both, 6:12], rtol=0.0, atol=1e-12 / half)


@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
@pytest.mark.parametrize("threads", [128, 256])
def test_quadratic_session_reproduces_reference(interp, threads):
    reference = _speckle(256, 9)
    current = _curved(reference, (2.6, -3.4))
    subset, search = 13, 40
    centers = _grid(256, subset // 2, 8)
    geometry = ZNCCGeometry(subset, search)
    with OpenCVCPUZNCCMatcher(reference, centers, geometry, n_workers=1) as matcher:
        compact = matcher.match(current)
    tx = np.rint(centers[:, 0]).astype(np.int64)
    ty = np.rint(centers[:, 1]).astype(np.int64)
    settings = ref.ICGNSettings(interpolation=interp, seed_retry=True, shape="quadratic")
    pre = ref.prepare_reference(reference, tx, ty, subset, shape="quadratic")
    prepared = ref.prepare_current(current, interp, backend="emulation")
    res_ref = ref.run_fixed_reference_icgn(
        compact, geometry, centers, pre, prepared, reference.shape, settings, backend="emulation",
    )
    session = backend.FixedReferenceICGNSession(
        reference, tx, ty, subset, settings, threads_per_block=threads,
    )
    try:
        assert session.algorithm == backend.FixedReferenceICGNSession.quadratic_algorithm
        assert session.d_hinv.shape == (len(centers), 144)
        handle = session.prepare_frame(current)
        res_gpu = ref.run_fixed_reference_icgn(
            compact, geometry, centers, session.precomp, handle, reference.shape, settings,
            refine=session.refine_batch,
        )
    finally:
        session.close()
    np.testing.assert_array_equal(session.precomp.status, pre.status)
    assert 0 < res_ref.accepted.sum() < len(centers)
    # The retry runs the quadratic neighbour prediction. On this input the points
    # it retries lie on the clipped image edge, where the true position leaves the
    # image, and the fold test (worker 0.14.5) refuses the folded neighbours that
    # 1.28.2 propagated there; tests/test_icgn_fold_and_departure.py checks a rescue.
    assert res_ref.retry_rounds >= 1
    _compare_quadratic(res_gpu, res_ref, centers, tx, ty, subset // 2)


@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
@pytest.mark.parametrize("subset,search,step", [(9, 45, 8), (41, 20, 16)])
def test_quadratic_session_reproduces_reference_float32(interp, subset, search, step):
    reference, _ = _float32_pair()
    current = _curved(reference, (2.6, -3.4))
    centers = _grid(256, subset // 2, step)
    geometry = ZNCCGeometry(subset, search)
    with OpenCVCPUZNCCMatcher(reference, centers, geometry, n_workers=1) as matcher:
        compact = matcher.match(current)
    tx = np.rint(centers[:, 0]).astype(np.int64)
    ty = np.rint(centers[:, 1]).astype(np.int64)
    settings = ref.ICGNSettings(interpolation=interp, seed_retry=True, shape="quadratic")
    pre = ref.prepare_reference(reference, tx, ty, subset, shape="quadratic")
    prepared = ref.prepare_current(current, interp, backend="emulation")
    res_ref = ref.run_fixed_reference_icgn(
        compact, geometry, centers, pre, prepared, reference.shape, settings, backend="emulation",
    )
    session = backend.FixedReferenceICGNSession(reference, tx, ty, subset, settings)
    try:
        handle = session.prepare_frame(current)
        res_gpu = ref.run_fixed_reference_icgn(
            compact, geometry, centers, session.precomp, handle, reference.shape, settings,
            refine=session.refine_batch,
        )
    finally:
        session.close()
    np.testing.assert_array_equal(session.precomp.status, pre.status)
    assert 0 < res_ref.accepted.sum()
    _compare_quadratic(res_gpu, res_ref, centers, tx, ty, subset // 2)


def test_quadratic_reference_kernel_reproduces_prepare_reference():
    reference = _speckle(128, 17).astype(np.float32)
    reference[60:80, 60:80] = 100.0                 # flat (singular) templates
    reference[5, 100] = np.nan                       # one non-finite template
    xs = np.arange(3, 125, 6)
    centers = np.asarray([(x, y) for y in xs for x in xs], dtype=np.int64)
    tx, ty = centers[:, 0], centers[:, 1]
    expected = ref.prepare_reference(reference, tx, ty, 15, shape="quadratic")
    session = backend.FixedReferenceICGNSession(
        reference, tx, ty, 15, ref.ICGNSettings("bspline5", shape="quadratic"))
    try:
        status = cp.asnumpy(session.d_status)
        gx = cp.asnumpy(session.d_gx)
        gy = cp.asnumpy(session.d_gy)
        zero_mean = cp.asnumpy(session.d_zero_mean)
        hinv = cp.asnumpy(session.d_hinv).reshape(-1, 12, 12)
    finally:
        session.close()
    np.testing.assert_array_equal(status, expected.status)
    usable = expected.usable
    assert usable.any() and (~usable).any()
    np.testing.assert_array_equal(gx[usable], expected.gx[usable])
    np.testing.assert_array_equal(gy[usable], expected.gy[usable])
    np.testing.assert_allclose(zero_mean[usable], expected.f_zm[usable], rtol=0, atol=1e-11)
    scale = np.max(np.abs(expected.hinv[usable]), axis=(1, 2))[:, None, None]
    assert np.max(np.abs(hinv[usable] - expected.hinv[usable]) / scale) < 1e-9


def test_quadratic_stateful_store_matches_the_session_invariants():
    from src.gpu_worker.shinari_gpu_zncc.stateful_store import CupySlotStore
    reference = _speckle(128, 23).astype(np.float32)
    xs = np.arange(20, 110, 15)
    centers = np.asarray([(x, y) for y in xs for x in xs], dtype=np.float64)
    templates, rings, edges = _template_block(reference, centers, 15)
    tx = np.rint(centers[:, 0]).astype(np.int64)
    ty = np.rint(centers[:, 1]).astype(np.int64)
    session = backend.FixedReferenceICGNSession(
        reference, tx, ty, 15, ref.ICGNSettings("bspline5", shape="quadratic"))
    store = CupySlotStore(len(centers), 15, shape="quadratic")
    try:
        store.stage(2 * np.arange(len(centers), dtype=np.int64), templates, rings, edges)
        store.fence()
        fields = store.icgn_fields()
        assert fields["d_hinv"].shape == (2 * len(centers), 144)
        slots = 2 * np.arange(len(centers))
        np.testing.assert_array_equal(cp.asnumpy(fields["d_status"])[slots], cp.asnumpy(session.d_status))
        for name in ("d_zero_mean", "d_gx", "d_gy", "d_norm", "d_hinv"):
            np.testing.assert_array_equal(cp.asnumpy(fields[name])[slots], cp.asnumpy(getattr(session, name)),
                                          err_msg=name)
    finally:
        store.close()
        session.close()


# ---------------------------------------------------------------- fold test
def test_min_jacobian_kernel_matches_the_reference_bitwise():
    """The device fold test of a quadratic warp equals warp_min_jacobian_det (worker 0.14.5)."""
    rng = np.random.default_rng(5)
    rows = rng.normal(0.0, 0.5, (257, 12))
    rows[:, 6:12] *= 0.05
    rows[3, 1] = np.nan
    rows[4, 9] = np.inf
    solver = np.ascontiguousarray(rows[:, list(ref.QUADRATIC_SOLVER_ORDER)])
    kernel = cp.RawKernel(backend._MIN_JACOBIAN_QUADRATIC_SOURCE, "icgn_min_jacobian_quadratic",
                          options=("--std=c++14",))
    d_rows = cp.asarray(solver)
    d_out = cp.empty(len(rows), dtype=cp.float64)
    for half in (2, 12, 30):
        kernel(((len(rows) + 127) // 128,), (128,), (d_rows, np.int32(len(rows)), np.int32(half), d_out))
        got = cp.asnumpy(d_out)
        want = ref.warp_min_jacobian_det(rows, half)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        finite = ~np.isnan(want)
        assert got[finite].tobytes() == want[finite].tobytes()


def _mirror_about_column(image, column):
    out = image.copy()
    for x in range(image.shape[1]):
        source = 2 * column - x
        if 0 <= source < image.shape[1]:
            out[:, x] = image[:, source]
    return out


@pytest.mark.parametrize("shape", ["affine", "quadratic"])
def test_session_marks_a_folded_warp_like_the_reference(shape):
    """An exact match through a mirror warp (ZNCC 1, determinant -1) is WARP_FOLDED."""
    reference = _speckle(96, 31).astype(np.float32)
    current = _mirror_about_column(reference, 47)
    cx = np.array([47], dtype=np.int64)
    cy = np.array([47], dtype=np.int64)
    settings = ref.ICGNSettings("bspline5", shape=shape)
    width = ref.p_width(shape)
    start = np.zeros((1, width))
    start[0, 1] = -2.0
    rows = np.arange(1)
    session = backend.FixedReferenceICGNSession(reference, cx, cy, 21, settings)
    try:
        gpu = session.refine_batch(session.prepare_frame(current), current.shape, settings,
                                   session.precomp, rows, cx.astype(np.float64), cy.astype(np.float64),
                                   start, np.ones(1, dtype=bool))
    finally:
        session.close()
    precomp = ref.prepare_reference(reference.astype(np.float64), cx, cy, 21, shape=shape)
    cpu = ref.refine_batch(ref.prepare_current(current, "bspline5"), current.shape, settings, precomp,
                           rows, cx.astype(np.float64), cy.astype(np.float64), start,
                           np.ones(1, dtype=bool), backend="emulation")
    assert gpu.status[0] == cpu.status[0] == ref.STATUS_WARP_FOLDED
    assert gpu.zncc[0] > 0.999 and cpu.zncc[0] > 0.999
