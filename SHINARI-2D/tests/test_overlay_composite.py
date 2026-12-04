"""Exact legacy pixels and bounded scratch for the CPU overlay compositor."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from src.gui.overlay_composite import OverlayCompositor


def _legacy_float(destination, foreground, alpha, mask=None):
    blended = (alpha * foreground.astype(np.float32)
               + (1 - alpha) * destination.astype(np.float32)).astype(np.uint8)
    if mask is None:
        destination[...] = blended
    else:
        destination[mask] = blended[mask]


def test_every_opacity_and_uint8_pair_preserves_float32_truncation():
    foreground = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None],
                                 (256, 256, 3)).copy()
    background = np.broadcast_to(np.arange(256, dtype=np.uint8)[:, None, None],
                                 (256, 256, 3)).copy()
    compositor = OverlayCompositor(max_scratch_bytes=49_152)
    for opacity in range(101):
        alpha = opacity / 100.0
        actual, expected = background.copy(), background.copy()
        _legacy_float(expected, foreground, alpha)
        compositor.blend_float32(actual, foreground, alpha)
        np.testing.assert_array_equal(actual, expected, err_msg=f"opacity={opacity}")
    assert compositor.scratch_bytes <= 49_152


@pytest.mark.parametrize("rounded", [False, True])
@pytest.mark.parametrize("budget", [24, 192, 16 * 1024 * 1024])
def test_masked_strided_roi_matches_legacy_without_changing_inputs(rounded, budget):
    rng = np.random.default_rng(20261027)
    base = rng.integers(0, 256, (29, 41, 3), dtype=np.uint8)
    source = rng.integers(0, 256, base.shape, dtype=np.uint8)
    original_source = source.copy()
    mask = rng.random((29, 41)) > .2
    original_mask = mask.copy()
    actual, expected = base.copy(), base.copy()
    ys, xs = slice(1, 28, 2), slice(2, 39)
    target, fg, valid = actual[ys, xs], source[ys, xs], mask[ys, xs]
    expected_roi = expected[ys, xs]
    compositor = OverlayCompositor(max_scratch_bytes=budget)
    if rounded:
        blended = cv2.addWeighted(fg, .65, expected_roi, .35, 0)
        expected_roi[valid] = blended[valid]
        compositor.blend_rounded(target, fg, .65, valid)
    else:
        _legacy_float(expected_roi, fg, .65, valid)
        compositor.blend_float32(target, fg, .65, valid)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(source, original_source)
    np.testing.assert_array_equal(mask, original_mask)
    assert compositor.scratch_bytes <= budget


@pytest.mark.parametrize("rounded", [False, True])
def test_same_view_input_keeps_legacy_rounding(rounded):
    rng = np.random.default_rng(21)
    actual = rng.integers(0, 256, (7, 19, 3), dtype=np.uint8)
    expected = actual.copy()
    compositor = OverlayCompositor(max_scratch_bytes=240)
    if rounded:
        expected[:] = cv2.addWeighted(expected, .6, expected, .4, 0)
        compositor.blend_rounded(actual, actual, .6)
    else:
        _legacy_float(expected, expected, .6)
        compositor.blend_float32(actual, actual, .6)
    np.testing.assert_array_equal(actual, expected)


def test_color_lookup_is_exact_owned_and_bounded_across_reuse():
    rng = np.random.default_rng(22)
    raw_indices = rng.integers(0, 256, (27, 53), dtype=np.uint8)
    indices = raw_indices[::2, 1:-1]
    table = rng.integers(0, 256, (256, 3), dtype=np.uint8)
    compositor = OverlayCompositor(max_scratch_bytes=96)
    colored = compositor.colorize(indices, table)
    expected = table[indices]
    np.testing.assert_array_equal(colored, expected)
    later = compositor.colorize(255 - indices, table)
    compositor.blend_float32(later, later, .65)
    np.testing.assert_array_equal(colored, expected)
    assert compositor.scratch_bytes <= 96
    compositor.clear()
    assert compositor.scratch_bytes == 0
    np.testing.assert_array_equal(colored, expected)


@pytest.mark.parametrize("colormap", [cv2.COLORMAP_JET, cv2.COLORMAP_TURBO])
def test_lookup_matches_fixed_apply_colormap(colormap):
    indices = np.arange(256, dtype=np.uint8).reshape(16, 16)
    table = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[None, :], colormap)[0]
    compositor = OverlayCompositor(max_scratch_bytes=93)
    np.testing.assert_array_equal(compositor.colorize(indices, table),
                                  cv2.applyColorMap(indices, colormap))


def test_shared_workspace_serializes_concurrent_calls():
    compositor = OverlayCompositor(max_scratch_bytes=960)

    def render(seed):
        rng = np.random.default_rng(seed)
        target = rng.integers(0, 256, (33, 59, 3), dtype=np.uint8)
        table = rng.integers(0, 256, (256, 3), dtype=np.uint8)
        indices = rng.integers(0, 256, target.shape[:2], dtype=np.uint8)
        foreground = compositor.colorize(indices, table)
        expected = target.copy()
        _legacy_float(expected, table[indices], .37)
        compositor.blend_float32(target, foreground, .37)
        return np.array_equal(target, expected)

    with ThreadPoolExecutor(max_workers=3) as executor:
        assert all(executor.map(render, range(6)))
    assert compositor.scratch_bytes <= 960


def test_partial_input_alias_is_rejected_before_any_write():
    base = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    original = base.copy()
    compositor = OverlayCompositor(max_scratch_bytes=24)
    with pytest.raises(ValueError, match="overlapping"):
        compositor.blend_float32(base[:, 1:], base[:, :-1], .6)
    np.testing.assert_array_equal(base, original)


def test_empty_images_do_not_allocate_scratch():
    compositor = OverlayCompositor()
    empty = np.empty((0, 10, 3), dtype=np.uint8)
    compositor.blend_float32(empty, empty, .6)
    compositor.blend_rounded(empty, empty, .6)
    assert compositor.colorize(empty[..., 0], np.zeros((256, 3), np.uint8)).shape == empty.shape
    assert compositor.scratch_bytes == 0
