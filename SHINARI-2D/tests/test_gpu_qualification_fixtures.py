"""Qualification scene validity and the preserved unsupported sparse scene."""
import os

import cv2
import numpy as np
import pytest

from tests.test_gpu_soak_report import _load_script, SOAK_PATH
from tests.test_gpu_qualification_record import _load_selfcheck


def test_local_unsafe_fixture_remains_unsafe_after_product_normalization():
    module = _load_selfcheck()
    evidence = module._progressive_unsafe_evidence(module._progressive_cases()[0])
    assert evidence["candidate_variance"] > 0
    assert abs(evidence["candidate_mean_minus_search_mean"]) > 0.1
    assert 0 < evidence["relative_variance"] < evidence["existing_guard_fraction"]


def test_dense_icgn_soak_fixture_is_deterministic_and_textured():
    module = _load_script(SOAK_PATH, "dense_soak_fixture_test")
    image = module.dense_icgn_speckle(256)
    assert image.dtype == np.uint8 and image.min() == 20 and image.max() == 235
    np.testing.assert_array_equal(image, module.dense_icgn_speckle(256))
    # The small S9 template needs real spatial variation throughout the scene;
    # quantized empty windows are inappropriate for the repeatability oracle.
    assert min(float(np.std(image[y:y+9, x:x+9])) for y in range(0, 247, 8)
               for x in range(0, 247, 8)) > 1


@pytest.mark.skipif(os.environ.get("SHINARI_TEST_CUDA") != "1", reason="explicit isolated CUDA run required")
def test_original_sparse_icgn_soak_scene_completes_low_texture_on_cuda():
    module = _load_script(SOAK_PATH, "sparse_soak_negative_test")
    geometry = module.ZNCCGeometry(9, 45)
    reference = module.speckle(1000)
    current = cv2.warpAffine(reference, np.float32([[1, 0, 3.25], [0, 1, 2.5]]),
                             (1000, 1000), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REFLECT)
    constants = module.worker_float32_constants(reference)
    reference, current = (module.to_worker_float32(value, constants)
                          for value in (reference, current))
    from shinari_gpu_zncc.cpu_backend import OpenCVCPUZNCCMatcher
    centers=module.centers_for(1000,geometry,10)
    centers=centers[::max(1,len(centers)//31)]
    with module.CupyFusedZNCCMatcher(reference, centers, geometry,
                                    options=module.FusedZNCCOptions(threads_per_block=512)) as matcher:
        gpu=matcher.match(current)
    with OpenCVCPUZNCCMatcher(reference,centers,geometry,n_workers=1) as matcher:
        cpu=matcher.match(current)
    assert gpu.actual_device=='cuda:0' and gpu.cpu_verified_subsets==0
    np.testing.assert_array_equal(gpu.peak_x,cpu.peak_x)
    np.testing.assert_array_equal(gpu.peak_y,cpu.peak_y)
    np.testing.assert_allclose(gpu.score,cpu.score,rtol=0,atol=1e-5,equal_nan=True)
