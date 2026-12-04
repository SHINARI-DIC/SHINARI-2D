"""CPU source contracts and opt-in real-CUDA extended-geometry comparisons."""
import os
import numpy as np
import pytest
from src.gpu_worker.shinari_gpu_zncc import fused_backend as fb
from src.gpu_worker.shinari_gpu_zncc import patch_correlation as pc
from src.gpu_worker.shinari_gpu_zncc.contracts import ZNCCGeometry

GPU = pytest.mark.skipif(os.environ.get("SHINARI_TEST_CUDA") != "1",
                         reason="explicit real CUDA run required")


def source(storage="shared"):
    return fb._kernel_source(ZNCCGeometry(21, 6), tile_width=4,
        track_top_two=False, min_window_variance_fraction=1e-4,
        min_safe_peak_correlation=.5, unroll_corr_at=True, patch_storage=storage)


def test_global_storage_preserves_correlation_and_reduction_source():
    shared, global_ = source(), source("global")
    # Every device helper before the kernel entry (finish_corr, corr_at,
    # candidate_better) must be unchanged by the global-storage rewrite.
    arithmetic_end = 'extern "C" __global__'
    assert shared.split(arithmetic_end)[0] == global_.split(arithmetic_end)[0]
    start = "    // Subtract one common mean"
    assert shared.split(start)[1] == global_.split(start)[1]
    assert "patch_workspace + (size_t)blockIdx.x * PATCH * PATCH" in global_
    assert "subset_base + (int)blockIdx.x" in global_
    assert "shared_template + NPIX" not in global_


def test_score_source_keeps_patch_mean_and_scalar_correlator():
    options = dict(tile_width=4, track_top_two=False, min_window_variance_fraction=1e-4,
                   min_safe_peak_correlation=.5, unroll_corr_at=True)
    score = fb._score_kernel_source(ZNCCGeometry(21, 6), **options)
    prefix = source().partition("    float best_value = -3.402823466e+38F;")[0]
    assert score.startswith(prefix.replace("void fused_zncc(", "void fused_score_at("))
    assert "corr_at<true>" in score


@pytest.mark.parametrize("value", ["cpu", "", None])
def test_invalid_storage_rejected(value):
    with pytest.raises(ValueError):
        fb.FusedZNCCOptions(patch_storage=value)


def test_rectangular_pair_source_and_empty_input_without_cuda():
    src = pc._source(21, 22, 21, 20)
    assert "#define RESPONSE 3" in src and "#define RESPONSE_H 1" in src
    assert "yy < TH" in src and "xx < TW" in src and "yy * TW + xx" in src
    assert "* PATCHW +" in src and "fmaf(q, tmpl[k], numerator)" in src
    assert pc.correlate_patch_pairs(np.empty((0, 21, 22), np.float32),
                                   np.empty((0, 21, 20), np.float32)).shape == (0, 1, 3)


def pattern(size=192):
    import cv2
    image = cv2.GaussianBlur(np.random.default_rng(20261024).normal(size=(size, size)).astype(np.float32), (0, 0), .8)
    image *= np.float32(64 / image.std())
    current = cv2.warpAffine(image, np.float32([[1, 0, .35], [0, 1, -.25]]), (size, size),
                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return image, current


def equal_results(a, b):
    for name in ("peak_x", "peak_y", "score", "cross", "valid", "response_bounds", "outside_max"):
        x, y = getattr(a, name), getattr(b, name)
        if x is None:
            assert y is None
        else:
            assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), name


@GPU
def test_shared_global_and_requested_scores_are_identical():
    ref, cur = pattern()
    centers = np.array([[10, 50], [181, 70], [55, 10], [90, 181], [80, 80]], np.float64)
    seeds = np.array([[2, 0], [-2, 0], [0, 2], [0, -2], [8, -7]], np.float64)
    active = np.ones(len(centers), bool)
    geometry = ZNCCGeometry(21, 12)
    opts = dict(threads_per_block=512, track_outside_max=True,
                patch_workspace_bytes=geometry.patch_size ** 2 * 4 * 2)
    with fb.CupyFusedZNCCMatcher(ref, centers, geometry,
            options=fb.FusedZNCCOptions(patch_storage="shared", **opts)) as shared, \
         fb.CupyFusedZNCCMatcher(ref, centers, geometry,
            options=fb.FusedZNCCOptions(patch_storage="global", **opts)) as global_:
        for mask in (active, np.array([True, False, True, False, True]), np.zeros(5, bool)):
            a = shared.match_seeded(cur, seeds, mask, full_domain=False)
            b = global_.match_seeded(cur, seeds, mask, full_domain=False)
            equal_results(a, b)
            cells = np.column_stack((a.peak_x, a.peak_y))
            sa = shared.score_seeded_positions(cur, seeds, cells, mask)
            sb = global_.score_seeded_positions(cur, seeds, cells, mask)
            assert sa.tobytes() == sb.tobytes()
            np.testing.assert_array_equal(sa[a.valid], a.cross[a.valid, 0])
            assert np.isnan(sa[~a.valid]).all()
        assert global_._patch_workspace.shape[0] == 2


@GPU
@pytest.mark.parametrize("subset,radius", [(41, 64), (151, 1)])
def test_geometry_beyond_shared_capacity_matches_cpu(subset, radius):
    from src.gpu_worker.shinari_gpu_zncc.cpu_backend import OpenCVCPUZNCCMatcher
    ref, cur = pattern(224)
    centers = np.array([[112., 112.]], np.float64)
    geometry = ZNCCGeometry(subset, radius)
    with fb.CupyFusedZNCCMatcher(ref, centers, geometry,
            options=fb.FusedZNCCOptions(threads_per_block=512)) as matcher:
        assert matcher.patch_storage == "global"
        actual = matcher.match(cur)
    with OpenCVCPUZNCCMatcher(ref, centers, geometry, n_workers=1) as cpu:
        expected = cpu.match(cur)
    np.testing.assert_array_equal(actual.peak_x, expected.peak_x)
    np.testing.assert_array_equal(actual.peak_y, expected.peak_y)
    np.testing.assert_array_equal(actual.valid, expected.valid)
    assert np.max(np.abs(actual.cross - expected.cross)) <= 1e-4
    assert actual.actual_device == "cuda:0" and actual.cpu_verified_subsets == 0


@GPU
@pytest.mark.parametrize("shape", [(23, 23, 21, 21), (21, 21, 19, 19), (21, 22, 21, 20), (22, 21, 20, 21)])
def test_rectangular_patch_maps_match_cpu(shape):
    import cv2
    ph, pw, th, tw = shape
    rng = np.random.default_rng(774)
    patches = rng.normal(0, 64, (3, ph, pw)).astype(np.float32)
    templates = np.ascontiguousarray(patches[:, :th, :tw])
    expected = np.stack([cv2.matchTemplate(p, t, cv2.TM_CCOEFF_NORMED)
                         for p, t in zip(patches, templates)])
    before = patches.tobytes(), templates.tobytes()
    actual = pc.correlate_patch_pairs(patches, templates)
    assert actual.shape == expected.shape and actual.dtype == np.float32
    assert np.max(np.abs(actual - expected)) <= 1e-4
    assert before == (patches.tobytes(), templates.tobytes())
