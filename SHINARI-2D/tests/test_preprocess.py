"""Tests for Gaussian smoothing and CLAHE in DIC image preprocessing.

Checks cover disabled preprocessing, image shape and dtype, float32 CLAHE
skipping, and Gaussian smoothing followed by CLAHE. Engine checks inspect the
stored reference, the centre displacement for one synthetic translation, and
mean correlation for one seeded noisy pair. Optional muDIC coverage checks
reference initialization and shape.

Run with the project Python environment:
    python -m pytest tests/test_preprocess.py -v
"""

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, preprocess_for_dic


def _speckle(size=200, seed=42):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float64)
    n = int(size * size / 40)
    xs = rng.integers(0, size, n); ys = rng.integers(0, size, n)
    img[ys, xs] = 255.0
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    img = (img - img.min()) / (img.max() - img.min()) * 220.0 + 20.0
    return img.astype(np.uint8)


def _shifted(img, dx=3, dy=2):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, img.shape[::-1])


class TestPreprocessForDic:
    def test_disabled_is_noop(self):
        img = _speckle()
        p = DICParameters()
        out = preprocess_for_dic(img, p)
        assert out is img  # The disabled path returns the input object.

    def test_blur_applied(self):
        img = _speckle()
        p = DICParameters(preprocess_blur_sigma=1.5)
        out = preprocess_for_dic(img, p)
        assert out is not img
        assert out.shape == img.shape and out.dtype == img.dtype
        # Gaussian smoothing reduces the standard deviation of this image.
        assert out.std() < img.std()

    def test_clahe_applied_uint8(self):
        # A low-contrast image (narrow range of 40-80)
        img = (_speckle().astype(np.float64) / 255.0 * 40 + 40).astype(np.uint8)
        p = DICParameters(preprocess_clahe=True)
        out = preprocess_for_dic(img, p)
        assert out.dtype == np.uint8
        # CLAHE widens the intensity range of this image.
        assert (int(out.max()) - int(out.min())) > (int(img.max()) - int(img.min()))

    def test_clahe_skipped_for_float32(self):
        img = _speckle().astype(np.float32)
        p = DICParameters(preprocess_clahe=True)
        out = preprocess_for_dic(img, p)
        # float32 is skipped (does not raise, values are unchanged)
        np.testing.assert_array_equal(out, img)

    def test_order_blur_then_clahe(self):
        img = _speckle()
        p = DICParameters(preprocess_blur_sigma=1.0, preprocess_clahe=True)
        out = preprocess_for_dic(img, p)
        manual = cv2.GaussianBlur(img, (0, 0), 1.0)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        manual = clahe.apply(manual)
        np.testing.assert_array_equal(out, manual)


class TestEngineIntegration:
    def test_engine_applies_preprocess_to_reference(self):
        img = _speckle()
        p_off = DICParameters(subset_size=21, step_size=10, search_range=8)
        p_on = DICParameters(subset_size=21, step_size=10, search_range=8,
                             preprocess_blur_sigma=1.0)
        e_off = DICEngine(p_off); e_off.set_reference_image(img)
        e_on = DICEngine(p_on); e_on.set_reference_image(img)
        n_off = e_off.intensity_normalization
        back_off = e_off._backend._ref / np.float32(2.0 ** n_off["scale_log2"]) + np.float32(n_off["offset"])
        assert np.array_equal(back_off, img.astype(np.float32))
        n_on = e_on.intensity_normalization
        back_on = e_on._backend._ref / np.float32(2.0 ** n_on["scale_log2"]) + np.float32(n_on["offset"])
        assert not np.array_equal(back_on, img.astype(np.float32))
        e_off.close(); e_on.close()

    def test_translation_detection_with_preprocess(self):
        ref = _speckle()
        cur = _shifted(ref, dx=5, dy=3)
        p = DICParameters(subset_size=21, step_size=20, search_range=15,
                          preprocess_blur_sigma=0.8, preprocess_clahe=True)
        eng = DICEngine(p)
        eng.set_reference_image(ref)
        res = eng.process_frame(cur)
        eng.close()
        u_c = res.u[res.u.shape[0] // 2, res.u.shape[1] // 2]
        v_c = res.v[res.v.shape[0] // 2, res.v.shape[1] // 2]
        assert abs(u_c - 5) < 2 and abs(v_c - 3) < 2

    def test_denoise_improves_correlation_on_noisy_pair(self):
        ref0 = _speckle(seed=1)
        cur0 = _shifted(ref0, dx=2, dy=1)
        rng = np.random.default_rng(99)
        noise_sigma = 35.0
        ref = np.clip(ref0 + rng.normal(0, noise_sigma, ref0.shape), 0, 255).astype(np.uint8)
        cur = np.clip(cur0 + rng.normal(0, noise_sigma, cur0.shape), 0, 255).astype(np.uint8)

        def mean_corr(**kw):
            p = DICParameters(subset_size=21, step_size=10, search_range=10, **kw)
            eng = DICEngine(p)
            eng.set_reference_image(ref)
            res = eng.process_frame(cur)
            eng.close()
            return float(np.nanmean(res.correlation))

        c_raw = mean_corr()
        c_den = mean_corr(preprocess_blur_sigma=1.2)
        assert c_den > c_raw  # Smoothing increases mean correlation for this seeded pair.


class TestMuDICReferenceInitialization:
    def test_mudic_reference_shape_if_available(self):
        pytest.importorskip("muDIC", reason="optional muDIC backend is unavailable", exc_type=ImportError)
        from src.core.dic_engine import muDICBackend
        p = DICParameters(method="muDIC", preprocess_blur_sigma=1.0)
        b = muDICBackend(p)
        img = _speckle()
        b.set_reference(img)
        assert b._ref is not None and b._ref.shape == img.shape
