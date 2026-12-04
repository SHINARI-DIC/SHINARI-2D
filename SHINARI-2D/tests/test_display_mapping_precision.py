"""Byte-level compatibility with the pre-optimization display conversion."""
import numpy as np
import pytest

from src.core.io_handler import legacy_uint8_from_decoded


def _previous_mapping(decoded, lower, upper, source_dtype=None):
    color = decoded[..., :3] if decoded.ndim == 3 and decoded.shape[-1] == 4 else decoded
    scaled = (color.astype(np.float32) - lower) / (upper - lower) * 255.0
    color8 = np.nan_to_num(
        np.clip(scaled, 0, 255), nan=0.0, posinf=255.0, neginf=0.0,
    ).astype(np.uint8)
    if color is decoded:
        return color8
    alpha = decoded[..., 3]
    dtype = np.dtype(source_dtype) if source_dtype is not None else decoded.dtype
    if np.issubdtype(dtype, np.integer):
        alpha_scaled = alpha.astype(np.float32) / float(np.iinfo(dtype).max) * 255.0
    else:
        alpha_scaled = alpha.astype(np.float32) * 255.0
    alpha8 = np.nan_to_num(
        np.clip(alpha_scaled, 0, 255), nan=0.0, posinf=255.0, neginf=0.0,
    ).astype(np.uint8)
    return np.concatenate((color8, alpha8[..., None]), axis=-1)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize('channels', [None, 3, 4])
@pytest.mark.parametrize('limits', [(0.0, 1.0), (-2.7, 120.7), (0.0, 65535.0), (-1e35, 1e35)])
def test_mapping_preserves_bytes_and_readonly_source(dtype, channels, limits):
    shape = (9, 13) if channels is None else (9, 13, channels)
    value = np.random.default_rng(51027).uniform(-500, 800, shape).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        value.flat[:5] = [np.nan, np.inf, -np.inf, 0.0, -0.0]
    for source in (value, value[::-1, ::2]):
        source.flags.writeable = False
        original = source.tobytes()
        expected = _previous_mapping(source, *limits)
        actual = legacy_uint8_from_decoded(source, *limits)
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
        assert source.tobytes() == original
        assert not np.shares_memory(source, actual)


@pytest.mark.parametrize('source_dtype', [np.uint8, np.uint16, np.float32])
def test_converted_rgba_retains_original_opacity_scale(source_dtype):
    source = np.random.default_rng(17).uniform(0, 65535, (7, 11, 4)).astype(np.float32)
    source[0, :3, 3] = [np.nan, np.inf, -np.inf]
    expected = _previous_mapping(source, -5.7, 100.2, source_dtype)
    actual = legacy_uint8_from_decoded(source, -5.7, 100.2, source_dtype)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('scalar_type', [float, np.float32, np.float64, np.int64])
def test_explicit_numpy_range_scalars_retain_rounding(scalar_type):
    lower, upper = scalar_type(10), scalar_type(137)
    # Include values on either side of every integer output boundary.
    edges = (np.arange(256) / 255 * 127 + 10).astype(np.float32)
    source = np.stack((np.nextafter(edges, -np.inf), edges,
                       np.nextafter(edges, np.inf)))
    expected = _previous_mapping(source, lower, upper)
    assert legacy_uint8_from_decoded(source, lower, upper).tobytes() == expected.tobytes()
