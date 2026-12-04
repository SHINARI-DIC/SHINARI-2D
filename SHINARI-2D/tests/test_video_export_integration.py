"""Integration tests for display composition, TIFF loading, and video output.

Synthetic arrays and temporary TIFF files exercise colour order, alpha opacity,
and display composition. The codec-marked test combines display composition
with VideoWriter; it does not exercise the interactive export dialog.
GUI tests use QT_QPA_PLATFORM=offscreen in environments without a display.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

# Use offscreen Qt unless the environment already selects another platform.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    """Reuse an existing QApplication or create one for this test module."""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    return app


def test_compose_display_image_returns_three_channel_uint8(main_window):
    """Check the composed image shape and its three-channel uint8 format."""
    w = main_window
    h, hw = 80, 100
    frame = (np.random.default_rng(42).random((h, hw)) * 255).astype(np.uint8)
    w._current_frame = frame
    w._reference_frame = frame.copy()
    w._image_size = (h, hw)
    img = w._compose_display_image(update_side_panels=False)
    assert img is not None
    assert img.ndim == 3
    assert img.shape == (h, hw, 3)
    assert img.dtype == np.uint8


@pytest.mark.parametrize("container", ["folder", "multipage"])
@pytest.mark.parametrize("sample_type", ["uint8", "uint16", "float32"])
def test_rgba_tiff_loader_contract_composites_alpha_once(
        tmp_path, container, sample_type):
    """Composite loaded TIFF colour and alpha opacity onto black exactly once."""
    import tifffile
    from src.core.io_handler import ImageLoader
    from src.gui.app_window import (
        _four_channel_to_bgr,
        _loader_four_channel_display_contract,
    )

    # Most pixels anchor the high-bit loader's 1st/99th percentiles at 0/1.
    rgba = np.zeros((40, 40, 4), dtype=np.float64)
    rgba[..., 3] = 1.0
    # Keep the colour-channel percentile range at exactly 0..1 without using
    # alpha as an accidental brightness anchor.
    rgba[:2, :, :3] = 1.0
    transparent = (24, 20)
    half = (25, 20)
    opaque = (26, 20)
    colour = np.asarray([200.0, 100.0, 50.0]) / 255.0  # RGB
    rgba[transparent] = (*colour, 0.0)
    rgba[half] = (*colour, 128.0 / 255.0)
    rgba[opaque] = (*colour, 1.0)
    if sample_type == "uint8":
        stored = np.rint(rgba * 255.0).astype(np.uint8)
    elif sample_type == "uint16":
        stored = np.rint(rgba * 65535.0).astype(np.uint16)
    else:
        stored = rgba.astype(np.float32)

    if container == "folder":
        source = tmp_path / f"folder_{sample_type}"
        source.mkdir()
        tifffile.imwrite(
            source / "capture1.tif", stored, photometric="rgb",
            extrasamples="unassalpha", metadata=None)
    else:
        source = tmp_path / f"stack_{sample_type}.tif"
        with tifffile.TiffWriter(source) as writer:
            writer.write(
                stored, photometric="rgb", extrasamples="unassalpha",
                metadata=None)

    loader = ImageLoader(str(source))
    try:
        loaded = loader.get_frame(0)
        assert loaded is not None
        assert loaded.dtype == np.uint8
        assert loaded.shape == (40, 40, 4)
        order, premultiplied = _loader_four_channel_display_contract(loader)
        assert order == "bgra"
        assert premultiplied is (container == "folder" and sample_type == "uint8")
        display = _four_channel_to_bgr(
            loaded, channel_order=order,
            alpha_is_premultiplied=premultiplied)
    finally:
        loader.close()

    # Fully transparent is black; half transparent is composed exactly once;
    # opaque keeps the correct RGB->BGR colour order.  High-bit percentile
    # quantisation can differ by one output level.
    np.testing.assert_allclose(display[transparent], [0, 0, 0], atol=1)
    np.testing.assert_allclose(display[half], [25, 50, 100], atol=2)
    np.testing.assert_allclose(display[opaque], [50, 100, 200], atol=2)


@pytest.mark.parametrize("container", ["folder", "multipage"])
def test_rgb_tiff_loader_uses_one_bgr_contract(container, tmp_path):
    """Load RGB TIFFs from a folder or multipage file in BGR channel order."""
    import tifffile
    from src.core.io_handler import ImageLoader

    rgb = np.zeros((24, 24, 3), dtype=np.uint8)
    rgb[..., 0] = 200
    rgb[..., 1] = 100
    rgb[..., 2] = 20
    if container == "folder":
        source = tmp_path / "rgb_folder"
        source.mkdir()
        tifffile.imwrite(
            source / "capture1.tif", rgb, photometric="rgb", metadata=None)
    else:
        source = tmp_path / "rgb_stack.tif"
        tifffile.imwrite(
            source, np.stack((rgb, rgb)), photometric="rgb", metadata=None)

    loader = ImageLoader(str(source))
    try:
        loaded = loader.get_frame(0)
    finally:
        loader.close()

    assert loaded is not None
    np.testing.assert_array_equal(loaded[0, 0], [20, 100, 200])


@pytest.mark.parametrize("container", ["folder", "multipage"])
def test_uint16_rgba_alpha_does_not_flatten_colour_contrast(
        container, tmp_path):
    """Exclude opaque alpha from colour scaling for uint16 TIFFs with a 12-bit colour range."""
    import tifffile
    from src.core.io_handler import ImageLoader

    ramp = np.linspace(500, 3500, 32 * 32, dtype=np.float64).reshape(32, 32)
    rgb = np.stack((ramp, ramp * 0.8, ramp * 0.6), axis=-1).astype(np.uint16)
    rgba = np.concatenate(
        (rgb, np.full((32, 32, 1), 65535, dtype=np.uint16)), axis=-1)

    def write_source(name, image):
        if container == "folder":
            source = tmp_path / name
            source.mkdir()
            target = source / "capture1.tif"
        else:
            source = tmp_path / f"{name}.tif"
            target = source
        tifffile.imwrite(
            target,
            image,
            photometric="rgb",
            extrasamples=("unassalpha" if image.shape[-1] == 4 else None),
            metadata=None,
        )
        return source

    rgb_loader = ImageLoader(str(write_source("rgb16", rgb)))
    rgba_loader = ImageLoader(str(write_source("rgba16", rgba)))
    try:
        loaded_rgb = rgb_loader.get_frame(0)
        loaded_rgba = rgba_loader.get_frame(0)
    finally:
        rgb_loader.close()
        rgba_loader.close()

    assert loaded_rgb is not None and loaded_rgba is not None
    np.testing.assert_array_equal(loaded_rgba[..., :3], loaded_rgb)
    assert np.all(loaded_rgba[..., 3] == 255)


def test_rgba_tiff_alpha_contract_cache_tracks_replaced_file(tmp_path):
    """Replacing a same-name TIFF must not retain its old dtype/alpha contract."""
    import tifffile
    from src.core.io_handler import ImageLoader
    from src.gui.app_window import _loader_four_channel_display_contract

    source = tmp_path / "replace_in_place"
    source.mkdir()
    target = source / "capture1.tif"
    rgba8 = np.zeros((24, 24, 4), dtype=np.uint8)
    rgba8[..., :3] = (200, 100, 50)
    rgba8[..., 3] = 128
    tifffile.imwrite(
        target, rgba8, photometric="rgb", extrasamples="unassalpha",
        metadata=None)
    first = ImageLoader(str(source))
    try:
        assert _loader_four_channel_display_contract(first) == ("bgra", True)
    finally:
        first.close()

    rgba32 = rgba8.astype(np.float32) / 255.0
    tifffile.imwrite(
        target, rgba32, photometric="rgb", extrasamples="unassalpha",
        metadata=None)
    second = ImageLoader(str(source))
    try:
        assert _loader_four_channel_display_contract(second) == ("bgra", False)
    finally:
        second.close()


@pytest.mark.parametrize("container", ["folder", "multipage"])
def test_associated_alpha_tiff_is_not_composited_twice(tmp_path, container):
    """Already-premultiplied TIFF colour remains single-composited."""
    import tifffile
    from src.core.io_handler import ImageLoader
    from src.gui.app_window import (
        _four_channel_to_bgr,
        _loader_four_channel_display_contract,
    )

    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    rgba[15, 15] = (100, 50, 25, 128)  # Premultiplied RGBA.
    if container == "folder":
        source = tmp_path / "associated"
        source.mkdir()
        target = source / "capture1.tif"
    else:
        source = tmp_path / "associated.tif"
        target = source
    tifffile.imwrite(
        target, rgba, photometric="rgb", extrasamples="assocalpha",
        metadata=None)

    loader = ImageLoader(str(source))
    try:
        loaded = loader.get_frame(0)
        assert loaded is not None
        order, premultiplied = _loader_four_channel_display_contract(loader)
        assert premultiplied is True
        display = _four_channel_to_bgr(
            loaded, channel_order=order,
            alpha_is_premultiplied=premultiplied)
    finally:
        loader.close()
    np.testing.assert_allclose(display[15, 15], [25, 50, 100], atol=1)


def test_compose_rgba_tiff_heatmap_returns_three_channels(main_window, tmp_path):
    """Check the shape and uint8 type of the three-channel RGBA TIFF heatmap output."""
    import tifffile
    from src.core.dic_engine import DICResult
    from src.core.io_handler import ImageLoader
    from src.gui.app_window import MainWindow

    source = tmp_path / "rgba_sequence"
    source.mkdir()
    rgba = np.zeros((80, 100, 4), dtype=np.uint8)
    rgba[..., :3] = (180, 100, 40)  # RGB
    rgba[..., 3] = 128
    tifffile.imwrite(
        source / "capture1.tif", rgba, photometric="rgb",
        extrasamples="unassalpha", metadata=None)
    loader = ImageLoader(str(source))
    window = main_window
    try:
        frame = loader.get_frame(0)
        assert frame is not None and frame.shape[2] == 4

        gx, gy = np.meshgrid(
            np.asarray([20.0, 40.0, 60.0]),
            np.asarray([20.0, 40.0, 60.0]),
        )
        z = np.full(gx.shape, 0.01, dtype=np.float32)
        result = DICResult(
            displacements=np.stack((z, z), axis=-1),
            correlation=np.ones_like(z), exx=z, eyy=z.copy(), exy=z.copy(),
            grid_x=gx.astype(np.float32), grid_y=gy.astype(np.float32),
        )
        window._loader = loader
        window._current_frame = frame
        window._reference_frame = frame.copy()
        window._image_size = frame.shape[:2]
        window._current_result = result
        window._results = [result]
        display = window._compose_display_image(update_side_panels=False)
        assert display is not None
        assert display.shape == (80, 100, 3)
        assert display.dtype == np.uint8
    finally:
        window._loader = None
        loader.close()
        window.close()


def test_compose_display_image_no_data_returns_none(main_window):
    w = main_window
    w._current_frame = None
    w._reference_frame = None
    img = w._compose_display_image(update_side_panels=False)
    assert img is None


@pytest.mark.codec
def test_compose_export_loop_writes_avi(main_window, tmp_path):
    """Feed synthetic frames through an export-loop equivalent and confirm an AVI is produced.

    _export_video, as called from the GUI, is interactive (uses QFileDialog, etc.),
    so here we directly loop over the lower-level VideoWriter + _compose_display_image instead.
    """
    from src.core.video_exporter import VideoWriter, compute_export_params

    w = main_window
    h, hw = 60, 80
    rng = np.random.default_rng(0)
    base = (rng.random((h, hw)) * 200 + 30).astype(np.uint8)

    # A simple frame sequence (10 frames)
    n_total = 10
    frames = [base + np.uint8(i * 5) for i in range(n_total)]
    w._reference_frame = base.copy()
    w._image_size = (h, hw)

    # Output parameters: speed=2, skip=2 -> 5 frames @ 60fps
    params = compute_export_params(
        base_fps=30.0, speed_multiplier=2.0, skip=2,
        frame_start=0, frame_end=n_total,
    )
    assert params["n_frames"] == 5
    assert params["out_fps"] == 60.0

    out = tmp_path / "integration.avi"
    written = 0
    with VideoWriter(str(out), fps=params["out_fps"], frame_size=(hw, h)) as writer:
        for idx in params["frame_indices"]:
            w._current_frame = frames[idx]
            img = w._compose_display_image(update_side_panels=False)
            assert img is not None
            assert img.shape == (h, hw, 3)
            writer.write(img)
            written += 1

    assert written == 5
    assert out.exists()
    # All five submitted frames must be present and decodable.
    cap = cv2.VideoCapture(str(out))
    try:
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert nf == 5
        decoded = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame is not None
            decoded += 1
        assert decoded == 5
    finally:
        cap.release()
