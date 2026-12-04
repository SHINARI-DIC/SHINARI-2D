"""Historical LK settings remain readable, but cannot execute another solver."""
from dataclasses import asdict

import numpy as np
import pytest

from src.core.dic_engine import (
    DICEngine, DICParameters, OpenCVBackend, RetiredDICMethodError,
    reference_intensity_normalization,
)


def test_historical_parameters_keep_method_and_lk_settings_on_roundtrip():
    saved = dict(method="OpticalFlow", lk_max_level=4, lk_max_iter=65, lk_epsilon=.003)
    params = DICParameters(**saved)
    restored = DICParameters(**asdict(params))
    assert {name: getattr(restored, name) for name in saved} == saved


@pytest.mark.parametrize("factory", [DICEngine, OpenCVBackend])
@pytest.mark.parametrize("mode", ["legacy_8bit", "native"])
@pytest.mark.parametrize("reference", ["fixed", "sequential", "adaptive"])
def test_retired_method_fails_before_tracking_or_matching(
        monkeypatch, factory, mode, reference):
    import src.core.dic_engine as core

    def unexpected(*args, **kwargs):
        pytest.fail("A retired method must fail before preparing any solver")

    monkeypatch.setattr(core.cv2, "calcOpticalFlowPyrLK", unexpected)
    monkeypatch.setattr(core, "GlobalMotionTracker", unexpected)
    monkeypatch.setattr(OpenCVBackend, "_tplmatch_one", unexpected)
    params = DICParameters(method="OpticalFlow", global_motion_comp=True,
                           update_reference=reference == "sequential",
                           adaptive_reference=reference == "adaptive",
                           extra={"intensity_mode": mode})
    with pytest.raises(RetiredDICMethodError):
        factory(params)
    assert params.method == "OpticalFlow"


def test_mutating_live_backend_to_retired_method_cannot_fall_through_to_zncc():
    params = DICParameters(subset_size=9, step_size=10, search_range=3, n_workers=1)
    engine = DICEngine(params)
    image = np.random.default_rng(812).integers(0, 256, (48, 48), dtype=np.uint8)
    try:
        engine.set_reference_image(image, roi=(10, 10, 28, 28))
        params.method = "OpticalFlow"
        with pytest.raises(RetiredDICMethodError):
            engine.process_frame(image)
    finally:
        engine.close()


@pytest.mark.parametrize("mode", ["legacy_8bit", "native"])
def test_historical_intensity_metadata_does_not_acquire_zncc_normalization(mode):
    params = DICParameters(method="OpticalFlow", extra={"intensity_mode": mode})
    image = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert reference_intensity_normalization(image, None, params) is None


def test_plain_zncc_does_not_use_gmc_optical_tracking(monkeypatch):
    import src.core.dic_engine as core

    def unexpected(*args, **kwargs):
        pytest.fail("ZNCC without GMC must not call the image trajectory tracker")

    monkeypatch.setattr(core.cv2, "calcOpticalFlowPyrLK", unexpected)
    image = np.random.default_rng(813).integers(0, 256, (48, 48), dtype=np.uint8)
    engine = DICEngine(DICParameters(subset_size=9, step_size=10, search_range=3,
                                     subpixel_method="icgn", n_workers=1))
    try:
        engine.set_reference_image(image, roi=(10, 10, 28, 28))
        result = engine.process_frame(image)
        np.testing.assert_allclose(result.displacements, 0., atol=1e-7, rtol=0)
        np.testing.assert_allclose(result.correlation, 1., atol=1e-7, rtol=0)
    finally:
        engine.close()
