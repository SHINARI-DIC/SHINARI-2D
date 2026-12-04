"""Tests for reference-image configuration, averaging, and DIC input compatibility.

Temporary PNG and TIFF sequences provide known intensities, deterministic noise,
and filename-ordering cases.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.io_handler import ImageLoader
from src.core.reference_builder import (
    ReferenceFrameConfig,
    build_averaged_reference,
    build_reference_from_config,
)


# ============================================================
# Helpers
# ============================================================

def _write_uniform_sequence(
    folder: Path, n: int, value: int = 128, size: int = 32
) -> None:
    """Write n PNGs into folder, all filled with the same value."""
    img = np.full((size, size), value, dtype=np.uint8)
    for i in range(n):
        cv2.imwrite(str(folder / f"frame_{i:03d}.png"), img)


def _write_noisy_sequence(
    folder: Path, n: int, mean: float = 128.0, sigma: float = 10.0, size: int = 64
) -> None:
    """Write uint8 PNGs from Gaussian samples clipped to [0, 255]."""
    rng = np.random.default_rng(20260523)
    for i in range(n):
        img = rng.normal(mean, sigma, size=(size, size))
        img = np.clip(img, 0, 255).astype(np.uint8)
        cv2.imwrite(str(folder / f"frame_{i:03d}.png"), img)


def _write_indexed_sequence(folder: Path, n: int, size: int = 16) -> None:
    """Fill frame i with the constant value i. Used for start_offset tests."""
    for i in range(n):
        img = np.full((size, size), i, dtype=np.uint8)
        cv2.imwrite(str(folder / f"frame_{i:03d}.png"), img)


# ============================================================
# ReferenceFrameConfig
# ============================================================

class TestReferenceFrameConfig:
    def test_defaults(self):
        c = ReferenceFrameConfig()
        assert c.enabled is False
        assert c.n_frames == 10
        assert c.start_offset == 0

    def test_n_zero_raises(self):
        with pytest.raises(ValueError, match="平均する画像数"):
            ReferenceFrameConfig(n_frames=0)

    def test_negative_offset_raises(self):
        with pytest.raises(ValueError, match="平均の開始位置"):
            ReferenceFrameConfig(start_offset=-1)

    def test_to_from_dict_roundtrip(self):
        c = ReferenceFrameConfig(enabled=True, n_frames=42, start_offset=7)
        d = c.to_dict()
        c2 = ReferenceFrameConfig.from_dict(d)
        assert c2.enabled is True
        assert c2.n_frames == 42
        assert c2.start_offset == 7

    def test_from_dict_none_returns_default(self):
        c = ReferenceFrameConfig.from_dict(None)
        assert c.enabled is False

    # --- range mode ---

    def test_range_defaults(self):
        c = ReferenceFrameConfig()
        assert c.use_range is False
        assert c.source_path is None
        assert c.ref_start == 0
        assert c.ref_end is None
        assert c.ref_step == 1

    def test_range_roundtrip(self):
        c = ReferenceFrameConfig(
            enabled=True, use_range=True, source_path="C:/ref/seq",
            ref_start=1, ref_end=50, ref_step=2,
        )
        c2 = ReferenceFrameConfig.from_dict(c.to_dict())
        assert c2.use_range is True
        assert c2.source_path == "C:/ref/seq"
        assert c2.ref_start == 1
        assert c2.ref_end == 50
        assert c2.ref_step == 2

    def test_range_end_sentinel_normalized(self):
        """ref_end=-1 (meaning "to the end") is normalized to None by from_dict."""
        c = ReferenceFrameConfig.from_dict(
            {"enabled": True, "use_range": True, "ref_end": -1}
        )
        assert c.ref_end is None

    def test_range_bad_end_raises(self):
        with pytest.raises(ValueError, match="参照範囲の終了位置"):
            ReferenceFrameConfig(enabled=True, use_range=True, ref_start=10, ref_end=5)

    def test_range_bad_step_raises(self):
        with pytest.raises(ValueError, match="参照範囲の画像間隔"):
            ReferenceFrameConfig(enabled=True, use_range=True, ref_step=0)


# ============================================================
# build_reference_from_config
# ============================================================

class TestBuildReferenceFromConfig:
    def test_disabled_returns_none(self, tmp_path):
        _write_uniform_sequence(tmp_path, n=5, value=128)
        loader = ImageLoader.from_folder(str(tmp_path))
        assert build_reference_from_config(loader, None) is None
        assert build_reference_from_config(
            loader, ReferenceFrameConfig(enabled=False)
        ) is None

    def test_count_mode_averages_analysis_loader(self, tmp_path):
        """Count mode averages n_frames images starting at start_offset."""
        _write_indexed_sequence(tmp_path, n=10)
        loader = ImageLoader.from_folder(str(tmp_path))
        cfg = ReferenceFrameConfig(enabled=True, n_frames=3, start_offset=5)
        ref = build_reference_from_config(loader, cfg)
        np.testing.assert_allclose(ref, 6.0, atol=1e-5)   # mean(5,6,7)

    def test_range_mode_same_source(self, tmp_path):
        """Range mode (source_path=None) averages a range of the same files used for analysis."""
        _write_indexed_sequence(tmp_path, n=20)
        loader = ImageLoader.from_folder(str(tmp_path))
        # Reference range [10:13] = frames 10,11,12 -> mean = 11
        cfg = ReferenceFrameConfig(
            enabled=True, use_range=True, ref_start=10, ref_end=13, ref_step=1,
        )
        ref = build_reference_from_config(loader, cfg)
        assert ref.dtype == np.float32
        np.testing.assert_allclose(ref, 11.0, atol=1e-5)

    def test_range_mode_single_frame(self, tmp_path):
        """A one-frame range preserves that frame's pixel values."""
        _write_indexed_sequence(tmp_path, n=20)
        loader = ImageLoader.from_folder(str(tmp_path))
        cfg = ReferenceFrameConfig(
            enabled=True, use_range=True, ref_start=7, ref_end=8, ref_step=1,
        )
        ref = build_reference_from_config(loader, cfg)
        np.testing.assert_allclose(ref, 7.0, atol=1e-5)

    def test_range_mode_separate_source(self, tmp_path):
        """A separate source_path supplies the reference images."""
        analysis_dir = tmp_path / "analysis"
        ref_dir = tmp_path / "reference"
        analysis_dir.mkdir()
        ref_dir.mkdir()
        # Distinct intensities identify which source supplied the reference.
        _write_uniform_sequence(analysis_dir, n=8, value=200)
        _write_uniform_sequence(ref_dir, n=8, value=50)

        loader = ImageLoader.from_folder(str(analysis_dir))
        cfg = ReferenceFrameConfig(
            enabled=True, use_range=True, source_path=str(ref_dir),
            ref_start=0, ref_end=5, ref_step=1,
        )
        ref = build_reference_from_config(loader, cfg)
        np.testing.assert_allclose(ref, 50.0, atol=1e-5)

    def test_range_mode_separate_source_does_not_require_analysis_loader(
            self, tmp_path):
        """An explicit reference source can be previewed before analysis input."""
        _write_uniform_sequence(tmp_path, n=4, value=73)
        cfg = ReferenceFrameConfig(
            enabled=True, use_range=True, source_path=str(tmp_path),
            ref_start=0, ref_end=4, ref_step=1,
        )

        ref = build_reference_from_config(None, cfg)

        np.testing.assert_allclose(ref, 73.0, atol=1e-5)

    def test_range_mode_separate_source_uses_natural_folder_order(self, tmp_path):
        """A separate source uses natural order: frame_2 precedes frame_10."""
        analysis_dir = tmp_path / "analysis-order"
        reference_dir = tmp_path / "reference-order"
        analysis_dir.mkdir()
        reference_dir.mkdir()
        _write_uniform_sequence(analysis_dir, n=1, value=1)
        assert cv2.imwrite(
            str(reference_dir / "frame_2.png"),
            np.full((16, 16), 2, dtype=np.uint8),
        )
        assert cv2.imwrite(
            str(reference_dir / "frame_10.png"),
            np.full((16, 16), 10, dtype=np.uint8),
        )
        loader = ImageLoader(
            str(analysis_dir), folder_order="lexical")
        cfg = ReferenceFrameConfig(
            enabled=True, use_range=True, source_path=str(reference_dir),
            ref_start=0, ref_end=1, ref_step=1,
        )

        ref = build_reference_from_config(loader, cfg)

        np.testing.assert_allclose(ref, 2.0, atol=1e-5)

    def test_range_mode_same_explicit_source_preserves_lexical_order(
            self, tmp_path):
        """A shared source preserves lexical order: frame_10 precedes frame_2."""
        source_dir = tmp_path / "shared-order"
        source_dir.mkdir()
        assert cv2.imwrite(
            str(source_dir / "frame_2.png"),
            np.full((16, 16), 2, dtype=np.uint8),
        )
        assert cv2.imwrite(
            str(source_dir / "frame_10.png"),
            np.full((16, 16), 10, dtype=np.uint8),
        )
        loader = ImageLoader(str(source_dir), folder_order="lexical")
        cfg = ReferenceFrameConfig(
            enabled=True, use_range=True, source_path=str(source_dir),
            ref_start=0, ref_end=1, ref_step=1,
        )

        ref = build_reference_from_config(loader, cfg)

        np.testing.assert_allclose(ref, 10.0, atol=1e-5)

    def test_range_mode_without_any_source_is_rejected(self):
        cfg = ReferenceFrameConfig(enabled=True, use_range=True)
        with pytest.raises(ValueError, match="入力データ"):
            build_reference_from_config(None, cfg)

    def test_uint16_reference_inherits_analysis_intensity_mapping(self, tmp_path):
        analysis_dir = tmp_path / "analysis16"
        reference_dir = tmp_path / "reference16"
        analysis_dir.mkdir()
        reference_dir.mkdir()
        analysis_raw = np.linspace(
            1000, 2000, 16 * 16, dtype=np.uint16).reshape(16, 16)
        reference_raw = np.linspace(
            1500, 4000, 16 * 16, dtype=np.uint16).reshape(16, 16)
        assert cv2.imwrite(str(analysis_dir / "frame_000.tif"), analysis_raw)
        assert cv2.imwrite(str(reference_dir / "frame_000.tif"), reference_raw)

        loader = ImageLoader.from_folder(str(analysis_dir))
        cfg = ReferenceFrameConfig(
            enabled=True,
            use_range=True,
            source_path=str(reference_dir),
            ref_start=0,
            ref_end=1,
        )
        reference = build_reference_from_config(loader, cfg)

        assert loader._float_display_range is not None
        lo, hi = loader._float_display_range
        expected = np.clip(
            (reference_raw.astype(np.float32) - lo) / (hi - lo) * 255.0,
            0.0,
            255.0,
        ).astype(np.uint8).astype(np.float32)
        np.testing.assert_array_equal(reference, expected)

    def test_range_mode_end_none_to_tail(self, tmp_path):
        """ref_end=None averages through to the end."""
        _write_indexed_sequence(tmp_path, n=6)
        loader = ImageLoader.from_folder(str(tmp_path))
        cfg = ReferenceFrameConfig(
            enabled=True, use_range=True, ref_start=2, ref_end=None, ref_step=1,
        )
        ref = build_reference_from_config(loader, cfg)
        np.testing.assert_allclose(ref, 3.5, atol=1e-5)

    def test_range_mode_empty_raises(self, tmp_path):
        """A reference range with no frames raises ValueError."""
        _write_uniform_sequence(tmp_path, n=3, value=128)
        loader = ImageLoader.from_folder(str(tmp_path))
        cfg = ReferenceFrameConfig(
            enabled=True, use_range=True, ref_start=10, ref_end=20, ref_step=1,
        )
        with pytest.raises(ValueError, match="画像がありません"):
            build_reference_from_config(loader, cfg)


# ============================================================
# build_averaged_reference
# ============================================================

class TestBuildAveragedReference:
    def test_average_of_uniform_frames(self, tmp_path):
        """If every frame has the same value, the average is that same value (as float32)."""
        _write_uniform_sequence(tmp_path, n=10, value=128)
        loader = ImageLoader.from_folder(str(tmp_path))
        avg = build_averaged_reference(loader, n_frames=10)
        assert avg.dtype == np.float32
        assert avg.shape == (32, 32)
        np.testing.assert_allclose(avg, 128.0, atol=1e-5)

    def test_average_reduces_gaussian_noise(self, tmp_path):
        """Check the mean and a noise bound for independent synthetic frames."""
        n = 100
        sigma = 10.0
        _write_noisy_sequence(tmp_path, n=n, mean=128.0, sigma=sigma)
        loader = ImageLoader.from_folder(str(tmp_path))
        avg = build_averaged_reference(loader, n_frames=n)
        # Clipping and conversion to uint8 can shift the sample mean.
        assert abs(float(avg.mean()) - 128.0) < 1.5
        # Independent, equal-variance noise gives sigma/sqrt(n) after averaging.
        # This fixture also includes finite sampling, clipping, and quantization.
        observed_std = float(avg.std())
        expected_std = sigma / np.sqrt(n)
        # This loose upper bound does not establish an exact reduction factor.
        assert observed_std < 3.0 * expected_std

    def test_dtype_is_float32(self, tmp_path):
        """Uniform uint8 input produces a float32 reference."""
        _write_uniform_sequence(tmp_path, n=5, value=100)
        loader = ImageLoader.from_folder(str(tmp_path))
        avg = build_averaged_reference(loader, n_frames=5)
        assert avg.dtype == np.float32

    def test_start_offset_skips_frames(self, tmp_path):
        """With offset=5, averaging starts from the 6th frame onward.

        With frame i filled with the constant value i:
          offset=0, n=3 -> avg = mean(0,1,2) = 1
          offset=5, n=3 -> avg = mean(5,6,7) = 6
        """
        _write_indexed_sequence(tmp_path, n=10)
        loader = ImageLoader.from_folder(str(tmp_path))
        avg0 = build_averaged_reference(loader, n_frames=3, start_offset=0)
        avg5 = build_averaged_reference(loader, n_frames=3, start_offset=5)
        np.testing.assert_allclose(avg0, 1.0, atol=1e-5)
        np.testing.assert_allclose(avg5, 6.0, atol=1e-5)

    def test_n_too_large_raises(self, tmp_path):
        """n + offset > total raises ValueError."""
        _write_uniform_sequence(tmp_path, n=5, value=128)
        loader = ImageLoader.from_folder(str(tmp_path))
        with pytest.raises(ValueError, match="入力画像数"):
            build_averaged_reference(loader, n_frames=10)
        with pytest.raises(ValueError, match="入力画像数"):
            build_averaged_reference(loader, n_frames=4, start_offset=3)

    def test_n_zero_raises(self, tmp_path):
        _write_uniform_sequence(tmp_path, n=3, value=128)
        loader = ImageLoader.from_folder(str(tmp_path))
        with pytest.raises(ValueError, match="平均する画像数"):
            build_averaged_reference(loader, n_frames=0)

    def test_negative_offset_raises(self, tmp_path):
        _write_uniform_sequence(tmp_path, n=3, value=128)
        loader = ImageLoader.from_folder(str(tmp_path))
        with pytest.raises(ValueError, match="平均の開始位置"):
            build_averaged_reference(loader, n_frames=2, start_offset=-1)

    def test_color_frame_supported(self, tmp_path):
        """Also works with color frames (H, W, 3)."""
        img = np.full((24, 24, 3), 100, dtype=np.uint8)
        # Give B/G/R distinct values so the averaged result can be checked per channel.
        img[..., 0] = 50
        img[..., 1] = 100
        img[..., 2] = 200
        for i in range(5):
            cv2.imwrite(str(tmp_path / f"frame_{i:03d}.png"), img)
        loader = ImageLoader.from_folder(str(tmp_path))
        avg = build_averaged_reference(loader, n_frames=5)
        assert avg.dtype == np.float32
        assert avg.shape == (24, 24, 3)
        # Each channel's value is preserved.
        np.testing.assert_allclose(avg[..., 0], 50.0, atol=1e-5)
        np.testing.assert_allclose(avg[..., 1], 100.0, atol=1e-5)
        np.testing.assert_allclose(avg[..., 2], 200.0, atol=1e-5)


# ============================================================
# DICEngine integration: template matching (TplMatch) with a float32 reference
# ============================================================

class TestDICEngineWithAveragedReference:
    """Template matching accepts a float32 reference and uint8 input.

    Each displacement component must be finite and within 1 pixel of zero.
    """

    def test_tplmatch_accepts_float32_reference(self, tmp_path):
        from src.core.dic_engine import DICEngine, DICParameters

        rng = np.random.default_rng(42)
        base = (rng.random((128, 128)) * 255).astype(np.uint8)
        for i in range(8):
            cv2.imwrite(str(tmp_path / f"frame_{i:03d}.png"), base)

        loader = ImageLoader.from_folder(str(tmp_path))
        ref_avg = build_averaged_reference(loader, n_frames=5)
        assert ref_avg.dtype == np.float32

        engine = DICEngine(DICParameters(
            method="TplMatch", subset_size=21, step_size=10, search_range=10,
        ))
        engine.set_reference_image(ref_avg)
        # The engine handles the reference/input dtype difference.
        frame = next(iter(loader.frames()))
        try:
            res = engine.process_frame(frame)
            # Require finite displacement at every grid point, including
            # points near the image boundary in this zero-motion fixture.
            finite = np.isfinite(res.u) & np.isfinite(res.v)
            assert np.all(finite)
            assert np.allclose(res.u, 0.0, atol=1.0)
            assert np.allclose(res.v, 0.0, atol=1.0)
        finally:
            engine.close()


def test_uint16_reference_native_keeps_file_values(tmp_path):
    from tests.native_input_support import write_tiff_folder

    analysis_dir, reference_dir = tmp_path / "analysis", tmp_path / "reference"
    analysis = np.linspace(1000, 2000, 16 * 16, dtype=np.uint16).reshape(16, 16)
    reference = np.linspace(1500, 4000, 16 * 16, dtype=np.uint16).reshape(16, 16)
    write_tiff_folder(analysis_dir, [analysis])
    write_tiff_folder(reference_dir, [reference])
    loader = ImageLoader(str(analysis_dir))
    try:
        config = ReferenceFrameConfig(
            enabled=True, use_range=True, source_path=str(reference_dir), ref_end=1,
        )
        actual = build_reference_from_config(loader, config, input_mode="native")
        np.testing.assert_array_equal(actual, reference.astype(np.float32))
        assert actual.dtype == np.float32
        assert loader._float_display_range == tuple(
            float(np.percentile(analysis.astype(np.float32), q)) for q in (1.0, 99.0)
        )
    finally:
        loader.close()


def test_float32_average_native(tmp_path):
    from tests.native_input_support import write_tiff_folder

    write_tiff_folder(tmp_path, [np.full((16, 16), value, dtype=np.float32) for value in (2, 2.5, 3)])
    loader = ImageLoader(str(tmp_path))
    try:
        for actual in (
            build_averaged_reference(loader, 3, input_mode="native"),
            build_reference_from_config(loader, ReferenceFrameConfig(enabled=True, n_frames=3), input_mode="native"),
        ):
            assert actual.dtype == np.float32
            np.testing.assert_array_equal(actual, np.full((16, 16), 2.5, dtype=np.float32))
    finally:
        loader.close()


def test_native_reference_range_with_other_dtype_raises(tmp_path):
    from tests.native_input_support import write_tiff_folder
    from src.core.io_handler import AnalysisFrameDtypeError

    write_tiff_folder(tmp_path, [
        np.full((16, 16), 2, dtype=np.float32),
        np.full((16, 16), 3, dtype=np.float32),
        np.full((16, 16), 1000, dtype=np.uint16),
    ])
    loader = ImageLoader(str(tmp_path))
    try:
        with pytest.raises(AnalysisFrameDtypeError) as caught:
            build_averaged_reference(loader, 3, input_mode="native")
        assert caught.value.index == 2
        assert caught.value.expected_dtype == "float32"
        assert caught.value.found_dtype == "uint16"
    finally:
        loader.close()
