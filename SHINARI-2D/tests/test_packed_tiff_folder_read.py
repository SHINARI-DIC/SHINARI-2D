"""Image folders of packed TIFF (9 to 15 bits per sample) keep their stored values.

OpenCV returns the samples of an unsigned single-channel TIFF stored with 10,
12 or 14 bits multiplied by 2 ** (16 - bits) (64, 16 and 4) and cannot decode
9, 11, 13 or 15 bits. The analysis loader reads a folder whose first TIFF is
packed with tifffile, as a single multi-page TIFF is read, shifts OpenCV's
values back when tifffile cannot decode them, and leaves every other image
type to OpenCV. Packed means unsigned MinIsBlack or MinIsWhite samples;
palette and signed samples keep OpenCV. Each file or page is shifted back by
its own bits. Without imagecodecs, a page OpenCV cannot decode either stops
with the setup.bat guidance. A project that stored OpenCV's values of a 10,
12 or 14-bit folder (version 1.26.3 and earlier) still accepts its moved
input folder.
"""

from __future__ import annotations

import shutil
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile

from src.core import io_handler
from src.core.dic_engine import (
    DICEngine,
    DICParameters,
    INTENSITY_MODE_EXTRA_KEY,
    INTENSITY_MODE_NATIVE,
)
from src.core.input_errors import ImagingUserError
from src.core.io_handler import ImageLoader
from src.core.source_relink import (
    MATCH,
    MISMATCH,
    expectation_from_state,
    open_relink_loader,
    verify_relinked_source,
)
from src.gui.user_errors import user_error_message
from src.preprocess.stack_io import ImageDecoderUnavailableError

SHAPE = (12, 18)
NATIVE = "native"
NATIVE_RECORD = {
    "schema": "shinari/intensity-conversion/2",
    "analysis_input_mode": "native",
    "source_dtype": "uint16",
}


def _frames(bits: int, count: int = 4, shape=SHAPE) -> list[np.ndarray]:
    """Distinct frames over the full range, each with its lowest bit set somewhere."""
    rng = np.random.default_rng(100 + bits)
    frames = []
    for _ in range(count):
        frame = rng.integers(0, 1 << bits, shape, dtype=np.uint16)
        frame[0, 0] = (1 << bits) - 1
        frame[0, 1] = 1
        frames.append(frame)
    return frames


def _write_packed(path: Path, image: np.ndarray, bits: int) -> None:
    tifffile.imwrite(path, image, bitspersample=bits, photometric="minisblack")


def _write_folder(folder: Path, frames, bits: int) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, frame in enumerate(frames):
        path = folder / f"img_{index:03d}.tif"
        _write_packed(path, frame, bits)
        paths.append(path)
    with tifffile.TiffFile(paths[0]) as tif:
        # Guard the premise: the writer really stored packed samples.
        assert tif.pages[0].bitspersample == bits
    return paths


def _same_decode(actual, expected) -> bool:
    if expected is None:
        return actual is None
    return (actual is not None and actual.dtype == expected.dtype
            and np.array_equal(actual, expected))


# ============================================================
# Values: random access and sequential reading agree with tifffile
# ============================================================

@pytest.mark.parametrize("bits", [9, 10, 11, 12, 13, 14, 15])
def test_packed_folder_values(tmp_path, bits):
    frames = _frames(bits)
    folder = tmp_path / "raw"
    _write_folder(folder, frames, bits)
    stack = tmp_path / "stack.tif"
    tifffile.imwrite(stack, np.stack(frames), bitspersample=bits, photometric="minisblack")
    expected = [frame.astype(np.float32) for frame in frames]

    loader = ImageLoader(str(folder))
    single = ImageLoader(str(stack))
    try:
        assert loader.packed_tiff_bits() == bits
        assert loader.source_dtype_name() == "uint16"
        # Random access reads the reference (and any frame read alone).
        for index, value in enumerate(expected):
            native = loader.get_analysis_frame(index, mode=NATIVE)
            assert native.dtype == np.float32
            np.testing.assert_array_equal(native, value)
            np.testing.assert_array_equal(
                native, single.get_analysis_frame(index, mode=NATIVE))
        # Sequential reading supplies the frames after the reference.
        streamed = list(loader.analysis_frames(mode=NATIVE))
        assert len(streamed) == len(frames)
        for frame, value in zip(streamed, expected):
            np.testing.assert_array_equal(frame, value)
        # The 8-bit display images match the single file, in order and alone.
        display = list(loader.frames())
        single_display = list(single.frames())
        assert len(display) == len(single_display) == len(frames)
        for index, image in enumerate(display):
            assert image.dtype == np.uint8
            np.testing.assert_array_equal(image, single_display[index])
            np.testing.assert_array_equal(loader.get_frame(index), image)
    finally:
        loader.close()
        single.close()

    ranged = ImageLoader(str(folder), start=1, end=4, step=2)
    try:
        assert ranged.total_frames() == 2
        np.testing.assert_array_equal(ranged.get_analysis_frame(0, mode=NATIVE), expected[1])
        selected = list(ranged.analysis_frames(mode=NATIVE))
        assert len(selected) == 2
        np.testing.assert_array_equal(selected[0], expected[1])
        np.testing.assert_array_equal(selected[1], expected[3])
    finally:
        ranged.close()


def test_packed_scale_leaves_the_correlation_result_unchanged(tmp_path, monkeypatch):
    """The 64-fold values of the previous reader give the same DIC result."""
    rng = np.random.default_rng(631)
    speckle = cv2.GaussianBlur(rng.uniform(0.0, 1.0, (96, 96)).astype(np.float32), (0, 0), 1.6)
    speckle = (speckle - speckle.min()) / (speckle.max() - speckle.min())
    reference = np.rint(speckle * 1023).astype(np.uint16)
    target = np.roll(reference, (1, 2), axis=(0, 1))
    folder = tmp_path / "speckle"
    _write_folder(folder, [reference, target], 10)

    def pair():
        loader = ImageLoader(str(folder))
        try:
            return [loader.get_analysis_frame(index, mode=NATIVE) for index in range(2)]
        finally:
            loader.close()

    current = pair()
    with monkeypatch.context() as patch:
        # The reader up to 1.26.3: OpenCV for every folder file.
        patch.setattr(io_handler, "_packed_tiff_bits", lambda path, *args, **kwargs: None)
        previous = pair()
    np.testing.assert_array_equal(previous[0], current[0] * 64)

    for subpixel in ("parabola", "icgn"):
        results = []
        for ref, cur in (current, previous):
            params = DICParameters(
                subset_size=21, step_size=10, search_range=5, n_workers=1,
                subpixel_method=subpixel,
                extra={INTENSITY_MODE_EXTRA_KEY: INTENSITY_MODE_NATIVE},
            )
            engine = DICEngine(params)
            try:
                engine.set_reference_image(ref)
                results.append(engine.process_frame(cur))
            finally:
                engine.close()
        assert np.isfinite(results[0].displacements).any()
        for name in ("displacements", "correlation"):
            np.testing.assert_array_equal(
                getattr(results[0], name), getattr(results[1], name), err_msg=subpixel)


def _packed_rows(image: np.ndarray, bits: int) -> list[bytes]:
    """Each row's samples packed most significant bit first, padded to a byte."""
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint32)
    return [np.packbits(((row.astype(np.uint32)[:, None] >> shifts) & 1).astype(np.uint8)
                        .ravel()).tobytes()
            for row in image]


def _packbits_literal(row: bytes) -> bytes:
    """PackBits of one row as literal runs of at most 128 bytes."""
    return b"".join(bytes([len(row[start:start + 128]) - 1]) + row[start:start + 128]
                    for start in range(0, len(row), 128))


def _write_raw_packed(path: Path, image: np.ndarray, bits: int, compression: int = 1, *,
                      photometric: int = 1, sampleformat: int = 1, colormap: bool = False) -> None:
    """Write a one-strip packed TIFF tag by tag.

    tifffile cannot compress packed samples, mark them signed, or store them
    in a palette page, so such files are built here.
    """
    rows = _packed_rows(image, bits)
    if compression == 1:
        data = b"".join(rows)
    elif compression == 8:  # Deflate
        data = zlib.compress(b"".join(rows))
    elif compression == 32773:  # PackBits, each row packed separately
        data = b"".join(_packbits_literal(row) for row in rows)
    else:
        raise AssertionError(compression)
    strip = data + b"\0" * (len(data) % 2)
    height, width = image.shape
    # Tag, type (3 SHORT, 4 LONG), count, value or offset: little-endian.
    entries = [
        (256, 4, 1, width), (257, 4, 1, height), (258, 3, 1, bits), (259, 3, 1, compression),
        (262, 3, 1, photometric), (273, 4, 1, 8), (277, 3, 1, 1), (278, 4, 1, height),
        (279, 4, 1, len(data)), (339, 3, 1, sampleformat),
    ]
    table = b""
    if colormap:
        # A grey colour map after the strip: red, green and blue ramps.
        ramp = np.arange(1 << bits, dtype=np.uint32) * 65535 // ((1 << bits) - 1)
        table = np.tile(ramp.astype("<u2"), 3).tobytes()
        entries.insert(-1, (320, 3, 3 << bits, 8 + len(strip)))
    ifd_offset = 8 + len(strip) + len(table)
    ifd = struct.pack("<H", len(entries)) + b"".join(
        struct.pack("<HHII", tag, kind, count, value) for tag, kind, count, value in entries)
    path.write_bytes(b"II" + struct.pack("<HI", 42, ifd_offset) + strip + table
                     + ifd + struct.pack("<I", 0))


@pytest.mark.parametrize("tifffile_on", [True, False])
@pytest.mark.parametrize("bits, compression", [(10, 8), (12, 32773), (14, 8)])
def test_packed_folder_of_compressed_files(tmp_path, monkeypatch, bits, compression, tifffile_on):
    frames = _frames(bits, count=3)
    folder = tmp_path / "compressed"
    folder.mkdir()
    for index, frame in enumerate(frames):
        _write_raw_packed(folder / f"img_{index:03d}.tif", frame, bits, compression)
    with tifffile.TiffFile(folder / "img_000.tif") as tif:
        page = tif.pages[0]
        # Guard the premise: the file really holds compressed packed samples.
        assert (page.bitspersample, int(page.compression)) == (bits, compression)
    if not tifffile_on:
        monkeypatch.setenv("SHINARI_USE_TIFFFILE", "0")

    loader = ImageLoader(str(folder))
    try:
        assert loader.packed_tiff_bits() == bits
        for index, frame in enumerate(frames):
            decoded = loader._decode_frame(index)
            assert decoded.dtype == np.uint16
            np.testing.assert_array_equal(decoded, frame)
        streamed = list(loader._iter_decoded())
        assert len(streamed) == len(frames)
        for decoded, frame in zip(streamed, frames):
            np.testing.assert_array_equal(decoded, frame)
    finally:
        loader.close()


@pytest.mark.parametrize("tifffile_on", [True, False])
def test_packed_folder_with_a_png_first(tmp_path, monkeypatch, tifffile_on):
    """The first TIFF decides the folder even when another format sorts first."""
    bits = 10
    frames = _frames(bits, count=2)
    folder = tmp_path / "png_first"
    folder.mkdir()
    png = np.random.default_rng(13).integers(0, 65536, SHAPE, dtype=np.uint16)
    assert cv2.imwrite(str(folder / "img_000.png"), png)
    for index, frame in enumerate(frames, start=1):
        _write_packed(folder / f"img_{index:03d}.tif", frame, bits)
    if not tifffile_on:
        monkeypatch.setenv("SHINARI_USE_TIFFFILE", "0")

    loader = ImageLoader(str(folder))
    try:
        assert loader.packed_tiff_bits() == bits
        expected = [png] + frames
        for index, value in enumerate(expected):
            decoded = loader._decode_frame(index)
            assert decoded.dtype == np.uint16
            np.testing.assert_array_equal(decoded, value)
        streamed = list(loader._iter_decoded())
        assert len(streamed) == len(expected)
        for decoded, value in zip(streamed, expected):
            np.testing.assert_array_equal(decoded, value)
    finally:
        loader.close()


def _without_imagecodecs(monkeypatch) -> None:
    """tifffile reads the tags of packed pages but cannot unpack their samples."""
    original = tifffile.TiffPage.asarray

    def refuse(page, *args, **kwargs):
        if 9 <= page.bitspersample <= 15:
            raise NotImplementedError(
                f"packints_decode of {page.bitspersample}-bit integers "
                "requires the 'imagecodecs' package")
        return original(page, *args, **kwargs)

    monkeypatch.setattr(tifffile.TiffPage, "asarray", refuse)


def _use_route(monkeypatch, route: str) -> None:
    """Select which decoder reads the packed pages."""
    if route == "switched_off":
        monkeypatch.setenv("SHINARI_USE_TIFFFILE", "0")
        monkeypatch.setattr(
            tifffile.TiffPage, "asarray",
            lambda *a, **kw: pytest.fail("tifffile must not decode pixels when switched off"))
    elif route == "tifffile_cannot_unpack":
        _without_imagecodecs(monkeypatch)
    else:
        assert route == "tifffile", route


@pytest.mark.parametrize("route", ["tifffile", "switched_off", "tifffile_cannot_unpack"])
def test_packed_folder_of_miniswhite_files(tmp_path, monkeypatch, route):
    """MinIsWhite samples are packed intensities as well; the stored values are kept."""
    bits = 12
    frames = _frames(bits, count=3)
    folder = tmp_path / "miniswhite"
    folder.mkdir()
    for index, frame in enumerate(frames):
        tifffile.imwrite(folder / f"img_{index:03d}.tif", frame,
                         bitspersample=bits, photometric="miniswhite")
    with tifffile.TiffFile(folder / "img_000.tif") as tif:
        page = tif.pages[0]
        # Guard the premise: packed samples with Photometric = MinIsWhite (0).
        assert (page.bitspersample, int(page.photometric)) == (bits, 0)
    _use_route(monkeypatch, route)

    loader = ImageLoader(str(folder))
    try:
        assert loader.packed_tiff_bits() == bits
        for index, frame in enumerate(frames):
            decoded = loader._decode_frame(index)
            assert decoded.dtype == np.uint16
            np.testing.assert_array_equal(decoded, frame)
        streamed = list(loader._iter_decoded())
        assert len(streamed) == len(frames)
        for decoded, frame in zip(streamed, frames):
            np.testing.assert_array_equal(decoded, frame)
    finally:
        loader.close()


@pytest.mark.parametrize("route", ["tifffile", "switched_off", "tifffile_cannot_unpack"])
def test_packed_folder_of_mixed_bits(tmp_path, monkeypatch, route):
    """Each packed file keeps its own bits, not the first file's, on every route."""
    files = [(10, _frames(10, 1)[0]), (12, _frames(12, 1)[0]),
             (14, _frames(14, 1)[0]), (10, _frames(10, 2)[1])]
    folder = tmp_path / "mixed_bits"
    folder.mkdir()
    for index, (bits, frame) in enumerate(files):
        _write_packed(folder / f"img_{index:03d}.tif", frame, bits)
    _use_route(monkeypatch, route)
    expected = [frame for _, frame in files]

    loader = ImageLoader(str(folder))
    try:
        assert loader.packed_tiff_bits() == 10
        for index, value in enumerate(expected):
            decoded = loader._decode_frame(index)
            assert decoded.dtype == np.uint16
            np.testing.assert_array_equal(decoded, value)
        streamed = list(loader._iter_decoded())
        assert len(streamed) == len(expected)
        for decoded, value in zip(streamed, expected):
            np.testing.assert_array_equal(decoded, value)
    finally:
        loader.close()


# ============================================================
# Scope: other image types keep the OpenCV decoder and values
# ============================================================

def _scope_writer(kind: str, rng):
    if kind == "1bit":
        return lambda path: tifffile.imwrite(
            path, rng.integers(0, 2, SHAPE) > 0, photometric="minisblack")
    if kind == "8bit":
        return lambda path: tifffile.imwrite(
            path, rng.integers(0, 256, SHAPE, dtype=np.uint8), photometric="minisblack")
    if kind == "16bit":
        # Values that fit in 10 bits, but stored as ordinary 16-bit samples.
        return lambda path: tifffile.imwrite(
            path, rng.integers(0, 1024, SHAPE, dtype=np.uint16), photometric="minisblack")
    if kind == "24bit":
        return lambda path: tifffile.imwrite(
            path, rng.integers(0, 1 << 24, SHAPE, dtype=np.uint32),
            bitspersample=24, photometric="minisblack")
    if kind == "float32":
        return lambda path: tifffile.imwrite(
            path, rng.uniform(0.0, 1000.0, SHAPE).astype(np.float32), photometric="minisblack")
    if kind == "rgb10":
        return lambda path: tifffile.imwrite(
            path, rng.integers(0, 1024, SHAPE + (3,), dtype=np.uint16),
            bitspersample=10, photometric="rgb")
    if kind == "palette10":
        # The samples are colour table indices, not intensities.
        return lambda path: _write_raw_packed(
            path, rng.integers(0, 1024, SHAPE, dtype=np.uint16), 10,
            photometric=3, colormap=True)
    if kind == "signed12":
        # Non-negative values, so the bit patterns do not depend on the sign.
        return lambda path: _write_raw_packed(
            path, rng.integers(0, 2048, SHAPE, dtype=np.uint16), 12, sampleformat=2)
    raise AssertionError(kind)


# Bits, Photometric and SampleFormat of the hand-built packed kinds, which only
# the excluded tag sets apart from a packed MinIsBlack page.
_SCOPE_PACKED_TAGS = {"palette10": (10, 3, 1), "signed12": (12, 1, 2)}


@pytest.mark.parametrize(
    "kind", ["1bit", "8bit", "16bit", "24bit", "float32", "rgb10", "palette10", "signed12"])
def test_packed_scope(tmp_path, kind):
    folder = tmp_path / kind
    folder.mkdir()
    write = _scope_writer(kind, np.random.default_rng(5))
    paths = [folder / f"img_{index:03d}.tif" for index in range(3)]
    for path in paths:
        write(path)
    if kind in _SCOPE_PACKED_TAGS:
        with tifffile.TiffFile(paths[0]) as tif:
            page = tif.pages[0]
            # Guard the premise: tifffile reads these tags, so the folder is
            # left to OpenCV because of them, not because of unreadable tags.
            assert (page.bitspersample, int(page.photometric),
                    int(page.sampleformat)) == _SCOPE_PACKED_TAGS[kind]
            assert (page.samplesperpixel, len(page.shape)) == (1, 2)

    loader = ImageLoader(str(folder))
    try:
        assert loader.packed_tiff_bits() is None
        for index, path in enumerate(paths):
            assert _same_decode(loader._decode_frame(index), io_handler._imread_any_path(path))
        if kind == "1bit":
            first = loader._decode_frame(0)
            assert first.dtype == np.uint8
            assert set(np.unique(first)) <= {0, 255}
    finally:
        loader.close()


@pytest.mark.parametrize("tifffile_on", [True, False])
def test_packed_scope_first_page_and_other_files_in_a_packed_folder(
        tmp_path, monkeypatch, tifffile_on):
    """Only the first page of a folder file is read; a plain 16-bit file keeps OpenCV."""
    bits = 10
    frames = _frames(bits, count=3)
    folder = tmp_path / "mixed"
    folder.mkdir()
    with tifffile.TiffWriter(folder / "img_000.tif") as writer:
        writer.write(frames[0], bitspersample=bits, photometric="minisblack")
        writer.write(frames[1], bitspersample=bits, photometric="minisblack")
    plain = np.random.default_rng(9).integers(0, 65536, SHAPE, dtype=np.uint16)
    tifffile.imwrite(folder / "img_001.tif", plain, photometric="minisblack")
    _write_packed(folder / "img_002.tif", frames[2], bits)
    if not tifffile_on:
        monkeypatch.setenv("SHINARI_USE_TIFFFILE", "0")

    loader = ImageLoader(str(folder))
    try:
        assert loader.packed_tiff_bits() == bits
        expected = [frames[0], plain, frames[2]]
        for index, value in enumerate(expected):
            decoded = loader._decode_frame(index)
            assert decoded.dtype == np.uint16
            np.testing.assert_array_equal(decoded, value)
        streamed = list(loader._iter_decoded())
        assert len(streamed) == 3
        for decoded, value in zip(streamed, expected):
            np.testing.assert_array_equal(decoded, value)
    finally:
        loader.close()


# ============================================================
# Alternate decoder: OpenCV's values shifted back, or a stop
# ============================================================

@pytest.mark.parametrize("bits", [10, 12, 14])
def test_packed_cv2_fallback(tmp_path, monkeypatch, bits):
    """Without imagecodecs, tifffile cannot unpack; OpenCV's values are shifted back."""
    frames = _frames(bits)
    folder = tmp_path / "raw"
    _write_folder(folder, frames, bits)
    original = tifffile.TiffPage.asarray
    refused = []

    def without_imagecodecs(page, *args, **kwargs):
        if 9 <= page.bitspersample <= 15:
            refused.append(page.bitspersample)
            raise NotImplementedError(
                f"packints_decode of {page.bitspersample}-bit integers "
                "requires the 'imagecodecs' package")
        return original(page, *args, **kwargs)

    monkeypatch.setattr(tifffile.TiffPage, "asarray", without_imagecodecs)
    loader = ImageLoader(str(folder))
    try:
        assert loader.packed_tiff_bits() == bits
        for index, frame in enumerate(frames):
            decoded = loader._decode_frame(index)
            assert decoded.dtype == np.uint16
            np.testing.assert_array_equal(decoded, frame)
            np.testing.assert_array_equal(
                loader.get_analysis_frame(index, mode=NATIVE), frame.astype(np.float32))
        streamed = list(loader.analysis_frames(mode=NATIVE))
        assert len(streamed) == len(frames)
        for frame, value in zip(streamed, frames):
            np.testing.assert_array_equal(frame, value.astype(np.float32))
    finally:
        loader.close()
    assert refused and set(refused) == {bits}


@pytest.mark.parametrize("name", ["ascii", "パック形式"])
def test_packed_cv2_fallback_when_tifffile_is_switched_off(tmp_path, monkeypatch, name):
    """SHINARI_USE_TIFFFILE=0: folder files and multi-page pages come from OpenCV."""
    bits = 12
    frames = _frames(bits)
    root = tmp_path / name
    folder = root / "raw"
    _write_folder(folder, frames, bits)
    stack = root / f"{name}.tif"
    tifffile.imwrite(stack, np.stack(frames), bitspersample=bits, photometric="minisblack")
    monkeypatch.setenv("SHINARI_USE_TIFFFILE", "0")
    monkeypatch.setattr(
        tifffile.TiffPage, "asarray",
        lambda *a, **kw: pytest.fail("tifffile must not decode pixels when switched off"))

    for source in (folder, stack):
        loader = ImageLoader(str(source))
        try:
            # A folder is decided once; each page of a stack by its own tags.
            assert loader.packed_tiff_bits() == (bits if source == folder else None)
            assert loader.total_frames() == len(frames)
            for index, frame in enumerate(frames):
                decoded = loader._decode_frame(index)
                assert decoded.dtype == np.uint16
                np.testing.assert_array_equal(decoded, frame)
            streamed = list(loader._iter_decoded())
            assert len(streamed) == len(frames)
            for decoded, frame in zip(streamed, frames):
                np.testing.assert_array_equal(decoded, frame)
        finally:
            loader.close()


@pytest.mark.parametrize("decoder", ["unscaled", "eight_bit"])
def test_packed_cv2_fallback_stops_when_the_values_cannot_be_restored(
        tmp_path, monkeypatch, decoder):
    """A decoder that does not shift the samples into the top bits stops the reading."""
    bits = 10
    frames = _frames(bits)
    folder = tmp_path / "raw"
    _write_folder(folder, frames, bits)
    stack = tmp_path / "stack.tif"
    tifffile.imwrite(stack, np.stack(frames), bitspersample=bits, photometric="minisblack")

    def other_decoder(image):
        # Stored values unscaled (low bits set), or an 8-bit image.
        return image if decoder == "unscaled" else (image >> 2).astype(np.uint8)

    monkeypatch.setenv("SHINARI_USE_TIFFFILE", "0")
    monkeypatch.setattr(
        io_handler, "_imread_any_path",
        lambda path, flags=cv2.IMREAD_UNCHANGED: other_decoder(tifffile.imread(path)))
    monkeypatch.setattr(
        io_handler.cv2, "imreadmulti",
        lambda path, start, count, flags=None: (
            True, [other_decoder(tifffile.imread(path, key=start))]))
    monkeypatch.setattr(
        io_handler, "_decode_page_any_path",
        lambda path, page_idx: (True, [other_decoder(tifffile.imread(path, key=page_idx))]))

    folder_loader = ImageLoader(str(folder))
    stack_loader = ImageLoader(str(stack))
    try:
        with pytest.raises(ImagingUserError) as caught:
            folder_loader.get_analysis_frame(0, mode=NATIVE)
        message = user_error_message(caught.value)
        assert message == caught.value.guidance
        lines = message.splitlines()
        assert len(lines) == 2
        assert "10 bit" in lines[0] and "setup.bat" in lines[1]
        with pytest.raises(ImagingUserError):
            list(folder_loader.analysis_frames(mode=NATIVE))
        with pytest.raises(ImagingUserError):
            stack_loader.get_frame(1)
    finally:
        folder_loader.close()
        stack_loader.close()


@pytest.mark.parametrize("cause", ["imagecodecs", "other"])
@pytest.mark.parametrize("bits", [9, 11, 13, 15])
def test_packed_folder_that_opencv_cannot_decode_either(tmp_path, monkeypatch, bits, cause):
    """Without imagecodecs, these bits stop with the image-processing window's guidance.

    Any other tifffile failure still reports an unreadable file.
    """
    frames = _frames(bits, count=2)
    folder = tmp_path / "raw"
    _write_folder(folder, frames, bits)
    # Guard the premise: OpenCV cannot decode these bits.
    assert io_handler._imread_any_path(folder / "img_000.tif") is None
    if cause == "imagecodecs":
        _without_imagecodecs(monkeypatch)
    else:
        def damaged(page, *args, **kwargs):
            raise ValueError("corrupted strip")

        monkeypatch.setattr(tifffile.TiffPage, "asarray", damaged)

    loader = ImageLoader(str(folder))
    try:
        assert loader.packed_tiff_bits() == bits
        if cause == "imagecodecs":
            with pytest.raises(ImagingUserError) as caught:
                loader.get_analysis_frame(0, mode=NATIVE)
            message = user_error_message(caught.value)
            assert message == caught.value.guidance
            assert message == user_error_message(ImageDecoderUnavailableError("missing"))
            lines = message.splitlines()
            assert len(lines) == 2 and "setup.bat" in lines[1]
            with pytest.raises(ImagingUserError):
                list(loader.analysis_frames(mode=NATIVE))
        else:
            assert loader._decode_frame(0) is None
            with pytest.raises(OSError):
                list(loader._iter_decoded())
    finally:
        loader.close()


@pytest.mark.parametrize("route", ["switched_off", "tifffile_cannot_unpack"])
@pytest.mark.parametrize("order", ["packed_first", "plain_first"])
def test_multipage_opencv_pages_follow_their_own_tags(tmp_path, monkeypatch, route, order):
    """Packed and ordinary pages in one stack each keep their stored values."""
    rng = np.random.default_rng(77)
    plain = rng.integers(0, 65536, SHAPE, dtype=np.uint16)
    plain[0, 0] = 1  # low bits set, so a shift by the first page's bits would stop
    # Ordinary values that happen to be multiples of 64, as OpenCV returns 10 bits.
    plain_x64 = (rng.integers(0, 1024, SHAPE, dtype=np.uint16) * 64).astype(np.uint16)
    if order == "packed_first":
        pages = [(_frames(10, 1)[0], 10), (plain, 16), (plain_x64, 16), (_frames(12, 1)[0], 12)]
    else:
        pages = [(plain, 16), (_frames(10, 1)[0], 10), (_frames(14, 1)[0], 14)]
    stack = tmp_path / f"{order}.tif"
    with tifffile.TiffWriter(stack) as writer:
        for image, bits in pages:
            extra = {} if bits == 16 else {"bitspersample": bits}
            writer.write(image, photometric="minisblack", **extra)
    with tifffile.TiffFile(stack) as tif:
        assert [page.bitspersample for page in tif.pages] == [bits for _, bits in pages]
    expected = [image for image, _ in pages]

    reference = ImageLoader(str(stack))
    try:
        # tifffile's values, which the OpenCV route must reproduce.
        for index, value in enumerate(expected):
            np.testing.assert_array_equal(reference._decode_frame(index), value)
    finally:
        reference.close()

    if route == "switched_off":
        monkeypatch.setenv("SHINARI_USE_TIFFFILE", "0")
        monkeypatch.setattr(
            tifffile.TiffPage, "asarray",
            lambda *a, **kw: pytest.fail("tifffile must not decode pixels when switched off"))
    else:
        original = tifffile.TiffPage.asarray

        def without_imagecodecs(page, *args, **kwargs):
            if 9 <= page.bitspersample <= 15:
                raise NotImplementedError("packints_decode requires the 'imagecodecs' package")
            return original(page, *args, **kwargs)

        monkeypatch.setattr(tifffile.TiffPage, "asarray", without_imagecodecs)

    loader = ImageLoader(str(stack))
    try:
        assert loader.packed_tiff_bits() is None
        assert loader.total_frames() == len(expected)
        for index, value in enumerate(expected):
            decoded = loader._decode_frame(index)
            assert decoded.dtype == np.uint16
            np.testing.assert_array_equal(decoded, value)
        streamed = list(loader._iter_decoded())
        assert len(streamed) == len(expected)
        for decoded, value in zip(streamed, expected):
            assert decoded.dtype == np.uint16
            np.testing.assert_array_equal(decoded, value)
    finally:
        loader.close()


# ============================================================
# Moving the input of a project that stored OpenCV's values
# ============================================================

def _expectation(source: Path, reference, display, *, preset=None, mode="folder",
                 results: int = 3, first_rel: int = 1):
    return expectation_from_state(
        preset=dict(preset if preset is not None else {"input_intensity_conversion": NATIVE_RECORD}),
        source_path=str(source), source_mode=mode, folder_order="natural",
        result_count=results, results_first_rel_idx=first_rel,
        analysis_reference=None if reference is None else np.array(reference, copy=True),
        analysis_reference_display=None if display is None else np.array(display, copy=True),
    )


def _verify(path: Path, exp):
    loader = open_relink_loader(path, exp)
    try:
        return verify_relinked_source(loader, exp)
    finally:
        loader.close()


@pytest.mark.parametrize("bits", [10, 12, 14])
def test_relink_accepts_legacy_packed(tmp_path, monkeypatch, bits):
    frames = _frames(bits)
    factor = 1 << (16 - bits)
    original = tmp_path / "raw"
    _write_folder(original, frames, bits)
    loader = ImageLoader(str(original))
    try:
        native = loader.get_analysis_frame(0, mode=NATIVE)
        display = loader.display_image(native, mode=NATIVE)
    finally:
        loader.close()
    with monkeypatch.context() as patch:
        # The 8-bit reference of a converted analysis, read as 1.26.3 did.
        patch.setattr(io_handler, "_packed_tiff_bits", lambda path, *args, **kwargs: None)
        previous = ImageLoader(str(original))
        try:
            legacy_eight_bit = previous.first_frame()
        finally:
            previous.close()
    # The original-value reference 1.26.3 stored: OpenCV's values as float32.
    legacy = frames[0].astype(np.float32) * np.float32(factor)
    # Its averaged reference over three frames, with the arithmetic of
    # build_averaged_reference (float64 sum, division, float32).
    total = np.zeros(SHAPE, np.float64)
    for frame in frames[:3]:
        total += (frame.astype(np.float32) * np.float32(factor)).astype(np.float64)
    legacy_average = (total / 3.0).astype(np.float32)
    average_preset = {
        "input_intensity_conversion": NATIVE_RECORD, "ref_custom_enabled": True,
        "ref_source_mode": "same", "ref_start": 0, "ref_end": 3, "ref_step": 1,
    }
    moved = tmp_path / "elsewhere" / "raw_moved"
    moved.parent.mkdir()
    shutil.move(str(original), str(moved))

    assert _verify(moved, _expectation(original, native, display)).status == MATCH
    assert _verify(moved, _expectation(original, legacy, display)).status == MATCH
    assert _verify(moved, _expectation(
        original, legacy_average, None, preset=average_preset,
        results=4, first_rel=0)).status == MATCH
    # A converted (8-bit) analysis needs no factor: its reference is unchanged.
    assert _verify(moved, _expectation(original, legacy_eight_bit, None, preset={})).status == MATCH

    # Any other factor is still a different input.
    for other in (factor // 2, factor * 2, 3):
        wrong = frames[0].astype(np.float32) * np.float32(other)
        check = _verify(moved, _expectation(original, wrong, display))
        assert (check.status, check.reason) == (MISMATCH, "content"), other

    # The factor is accepted only for a packed folder: not for an ordinary
    # 16-bit folder with the same values, nor for a packed multi-page TIFF.
    # Earlier versions read such a stack with tifffile, except with
    # SHINARI_USE_TIFFFILE=0 or for a page tifffile could not unpack; a
    # reference saved from OpenCV's values in those cases is refused as well.
    plain = tmp_path / "plain16"
    plain.mkdir()
    for index, frame in enumerate(frames):
        tifffile.imwrite(plain / f"img_{index:03d}.tif", frame, photometric="minisblack")
    assert _verify(plain, _expectation(plain, native, display)).status == MATCH
    check = _verify(plain, _expectation(plain, legacy, display))
    assert (check.status, check.reason) == (MISMATCH, "content")
    stack = tmp_path / "stack.tif"
    tifffile.imwrite(stack, np.stack(frames), bitspersample=bits, photometric="minisblack")
    assert _verify(stack, _expectation(stack, native, display, mode="multipage_tif")).status == MATCH
    check = _verify(stack, _expectation(stack, legacy, display, mode="multipage_tif"))
    assert (check.status, check.reason) == (MISMATCH, "content")


@pytest.mark.parametrize("bits", [9, 11, 13, 15])
def test_relink_refuses_a_factor_for_bits_opencv_cannot_read(tmp_path, bits):
    """No earlier version read 9, 11, 13 or 15 bits, so no stored reference holds a factor."""
    frames = _frames(bits)
    folder = tmp_path / "raw"
    _write_folder(folder, frames, bits)
    loader = ImageLoader(str(folder))
    try:
        assert loader.packed_tiff_bits() == bits
        native = loader.get_analysis_frame(0, mode=NATIVE)
        display = loader.display_image(native, mode=NATIVE)
    finally:
        loader.close()

    assert _verify(folder, _expectation(folder, native, display)).status == MATCH
    # The factor OpenCV would apply to these bits, and twice it (64 for 11 bits).
    for factor in (1 << (16 - bits), 1 << (17 - bits)):
        scaled = frames[0].astype(np.float32) * np.float32(factor)
        check = _verify(folder, _expectation(folder, scaled, display))
        assert (check.status, check.reason) == (MISMATCH, "content"), factor
