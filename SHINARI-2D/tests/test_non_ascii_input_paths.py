"""Input images must load from folders and files named in any language.

OpenCV's file-name readers (``imread``, ``imreadmulti``, ``imcount``) cannot
open a Windows path that contains characters outside ASCII, so every reader
on the input side has to work from the file's bytes instead. These tests put
the same images under Japanese, accented Latin, and Simplified Chinese names
and read them through the analysis loader, the preprocessing stack, and the
I0 background step.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile

from src.core import io_handler
from src.core.input_errors import ImagePageReadError
from src.core.io_handler import ImageLoader
from src.preprocess.stack_io import ImageStack
from src.preprocess.steps.i0_correction import I0CorrectionStep


# (folder name, file-name stem): every component is outside ASCII.
NAMES = [
    pytest.param("スナップ撮影", "試験片", id="japanese"),
    pytest.param("José_données", "éprouvette", id="accented-latin"),
    pytest.param("测试数据", "试样", id="simplified-chinese"),
]

HEIGHT, WIDTH = 24, 32


def _frames(count: int = 3) -> list[np.ndarray]:
    """Distinct uint8 frames so a wrong or repeated frame is detectable."""
    base = np.arange(HEIGHT * WIDTH, dtype=np.uint16).reshape(HEIGHT, WIDTH) % 200
    return [(base + 10 * index).astype(np.uint8) for index in range(count)]


def _write_image(path: Path, image: np.ndarray) -> None:
    """Write through Python's own file API so setup never depends on OpenCV paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in (".tif", ".tiff"):
        tifffile.imwrite(path, image)
        return
    ok, encoded = cv2.imencode(path.suffix, image)
    assert ok
    path.write_bytes(encoded.tobytes())


def _write_sequence(folder: Path, stem: str, ext: str, frames) -> list[Path]:
    paths = [folder / f"{stem}_{index:03d}.{ext}" for index in range(len(frames))]
    for path, frame in zip(paths, frames):
        _write_image(path, frame)
    return paths


def _write_multipage(path: Path, frames, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffWriter(path, **kwargs) as writer:
        for frame in frames:
            writer.write(frame, photometric="minisblack")


def test_names_in_this_file_are_outside_ascii():
    """Guard the premise: an ASCII-only name would make every test vacuous."""
    for param in NAMES:
        folder, stem = param.values
        assert not folder.isascii()
        assert not stem.isascii()


# ============================================================
# Analysis loader: image folders
# ============================================================

@pytest.mark.parametrize("folder_name, stem", NAMES)
@pytest.mark.parametrize("ext", ["tif", "png", "bmp", "jpg"])
def test_loader_reads_image_folder(tmp_path, folder_name, stem, ext):
    frames = _frames()
    folder = tmp_path / folder_name
    _write_sequence(folder, stem, ext, frames)
    lossless = ext != "jpg"

    loader = ImageLoader(str(folder))
    try:
        assert loader.mode == "folder"
        assert loader.total_frames() == 3
        for index, expected in enumerate(frames):
            frame = loader.get_frame(index)
            assert frame is not None, f"frame {index} was not read"
            assert frame.shape[:2] == (HEIGHT, WIDTH)
            if lossless:
                np.testing.assert_array_equal(frame, expected)
        streamed = list(loader.frames())
        assert len(streamed) == 3
        if lossless:
            for frame, expected in zip(streamed, frames):
                np.testing.assert_array_equal(frame, expected)
        first = loader.first_frame()
        assert first is not None
        meta = loader.get_video_metadata()
        assert (meta.n_frames, meta.width, meta.height) == (3, WIDTH, HEIGHT)
    finally:
        loader.close()


@pytest.mark.parametrize("folder_name, stem", NAMES)
def test_loader_reads_sixteen_bit_folder_like_an_ascii_folder(tmp_path, folder_name, stem):
    """The byte reader must keep bit depth so display scaling is unchanged."""
    rng = np.random.default_rng(7)
    frames = [rng.integers(0, 4096, (HEIGHT, WIDTH), dtype=np.uint16) for _ in range(2)]
    plain = tmp_path / "plain"
    named = tmp_path / folder_name
    _write_sequence(plain, "frame", "png", frames)
    _write_sequence(named, stem, "png", frames)

    reference = ImageLoader(str(plain))
    loader = ImageLoader(str(named))
    try:
        for index in range(2):
            expected = reference.get_frame(index)
            frame = loader.get_frame(index)
            assert expected is not None and frame is not None
            assert frame.dtype == np.uint8
            np.testing.assert_array_equal(frame, expected)
    finally:
        reference.close()
        loader.close()


# ============================================================
# Analysis loader: multi-page TIFF and single still images
# ============================================================

@pytest.mark.parametrize("folder_name, stem", NAMES)
@pytest.mark.parametrize("reader", ["tifffile", "opencv"])
def test_loader_reads_multipage_tiff(monkeypatch, tmp_path, folder_name, stem, reader):
    frames = _frames(5)
    path = tmp_path / folder_name / f"{stem}.tif"
    _write_multipage(path, frames)
    if reader == "opencv":
        monkeypatch.setattr(io_handler, "_use_tifffile_streaming", lambda: False)

    loader = ImageLoader(str(path))
    try:
        assert loader.mode == "multipage_tif"
        assert loader.raw_total_frames() == 5
        assert loader.total_frames() == 5
        for index, expected in enumerate(frames):
            np.testing.assert_array_equal(loader.get_frame(index), expected)
        streamed = list(loader.frames())
        assert len(streamed) == 5
        for frame, expected in zip(streamed, frames):
            np.testing.assert_array_equal(frame, expected)
    finally:
        loader.close()

    ranged = ImageLoader(str(path), start=1, end=5, step=2)
    try:
        assert ranged.total_frames() == 2
        np.testing.assert_array_equal(ranged.get_frame(1), frames[3])
        selected = list(ranged.frames())
        assert len(selected) == 2
        np.testing.assert_array_equal(selected[0], frames[1])
        np.testing.assert_array_equal(selected[1], frames[3])
    finally:
        ranged.close()


@pytest.mark.parametrize("folder_name, stem", NAMES)
def test_opencv_page_reader_decodes_one_page_at_a_time(monkeypatch, tmp_path, folder_name, stem):
    """Counting reads no pixels and each read decodes exactly the requested page."""
    frames = _frames(5)
    path = tmp_path / folder_name / f"{stem}.tif"
    _write_multipage(path, frames)
    monkeypatch.setattr(io_handler, "_use_tifffile_streaming", lambda: False)
    monkeypatch.setattr(
        io_handler.cv2, "imread",
        lambda *a, **kw: pytest.fail("the file name must not reach OpenCV"))
    monkeypatch.setattr(
        io_handler.cv2, "imreadmulti",
        lambda *a, **kw: pytest.fail("the file name must not reach OpenCV"))
    monkeypatch.setattr(
        io_handler.cv2, "imcount",
        lambda *a, **kw: pytest.fail("the file name must not reach OpenCV"))
    original = io_handler.cv2.imdecodemulti
    requested = []

    def bounded_decode(buf, flags, *args, **kwargs):
        page_range = kwargs["range"]
        requested.append(tuple(int(value) for value in page_range))
        return original(buf, flags, *args, **kwargs)

    monkeypatch.setattr(io_handler.cv2, "imdecodemulti", bounded_decode)
    monkeypatch.setattr(
        io_handler.cv2, "imdecode",
        lambda *a, **kw: pytest.fail("counting TIFF pages must not decode pixels"))

    loader = ImageLoader(str(path), start=1, end=5, step=2)
    try:
        assert loader.total_frames() == 2
        assert requested == []
        assert [int(frame[0, 0]) for frame in loader.frames()] == [
            int(frames[1][0, 0]), int(frames[3][0, 0]),
        ]
        assert requested == [(1, 2), (3, 4)]
    finally:
        loader.close()
    # The mapping is released after each read; Windows refuses to delete a
    # file that is still mapped.
    path.unlink()


@pytest.mark.parametrize("folder_name, stem", NAMES)
def test_failed_tifffile_page_falls_back_to_opencv_bytes(monkeypatch, tmp_path, folder_name, stem):
    """A page tifffile cannot decode is read alone by the alternate decoder."""
    frames = _frames(4)
    path = tmp_path / folder_name / f"{stem}.tif"
    _write_multipage(path, frames)
    original = ImageLoader._tiff_page_image
    failed = []

    def flaky(page):
        if page.index == 2:
            failed.append(page.index)
            raise ValueError("injected codec failure")
        return original(page)

    monkeypatch.setattr(ImageLoader, "_tiff_page_image", staticmethod(flaky))
    loader = ImageLoader(str(path))
    try:
        streamed = list(loader.frames())
        assert failed == [2]
        assert len(streamed) == 4
        for frame, expected in zip(streamed, frames):
            np.testing.assert_array_equal(frame, expected)
        np.testing.assert_array_equal(loader.get_frame(2), frames[2])
    finally:
        loader.close()


@pytest.mark.parametrize("folder_name, stem", NAMES)
@pytest.mark.parametrize("ext", ["png", "bmp", "jpg"])
def test_loader_reads_single_still_image_file(tmp_path, folder_name, stem, ext):
    """A lone PNG/BMP/JPEG is one frame; it never goes through tifffile."""
    image = _frames(1)[0]
    path = tmp_path / folder_name / f"{stem}.{ext}"
    _write_image(path, image)

    loader = ImageLoader(str(path))
    try:
        assert loader.total_frames() == 1
        frame = loader.get_frame(0)
        assert frame is not None
        assert frame.shape[:2] == (HEIGHT, WIDTH)
        if ext != "jpg":
            np.testing.assert_array_equal(frame, image)
        assert len(list(loader.frames())) == 1
        assert loader.get_frame(1) is None
    finally:
        loader.close()


@pytest.mark.parametrize(
    "writer_kwargs",
    [
        pytest.param({}, id="little-endian"),
        pytest.param({"byteorder": ">"}, id="big-endian"),
        pytest.param({"bigtiff": True}, id="bigtiff"),
        pytest.param({"bigtiff": True, "byteorder": ">"}, id="bigtiff-big-endian"),
    ],
)
def test_tiff_page_count_from_directory_chain(tmp_path, writer_kwargs):
    plain = tmp_path / "stack.tif"
    _write_multipage(plain, _frames(7), **writer_kwargs)
    path = tmp_path / "データ" / "積層.tif"
    path.parent.mkdir()
    shutil.copyfile(plain, path)

    assert io_handler._tiff_directory_count(path) == 7
    with tifffile.TiffFile(path) as tif:
        assert len(tif.pages) == 7
    if str(plain).isascii():
        # Same answer as the reader this count stands in for.
        assert cv2.imcount(str(plain), cv2.IMREAD_UNCHANGED) == 7


def test_tiff_page_count_rejects_other_and_damaged_files(tmp_path):
    folder = tmp_path / "データ"
    png = folder / "画像.png"
    _write_image(png, _frames(1)[0])
    assert io_handler._tiff_directory_count(png) is None
    assert io_handler._tiff_directory_count(folder / "無い.tif") is None

    empty = folder / "空.tif"
    empty.write_bytes(b"")
    assert io_handler._tiff_directory_count(empty) is None

    # A directory chain that points back to itself must terminate.
    looped = folder / "循環.tif"
    _write_multipage(looped, _frames(2))
    data = bytearray(looped.read_bytes())
    first = int.from_bytes(data[4:8], "little")
    entries = int.from_bytes(data[first:first + 2], "little")
    next_field = first + 2 + 12 * entries
    data[next_field:next_field + 4] = first.to_bytes(4, "little")
    looped.write_bytes(bytes(data))
    assert io_handler._tiff_directory_count(looped) == 1

    # A chain that runs past the end of the file stops at the last real page.
    truncated = folder / "切詰.tif"
    data[next_field:next_field + 4] = (len(data) + 4096).to_bytes(4, "little")
    truncated.write_bytes(bytes(data))
    assert io_handler._tiff_directory_count(truncated) == 1


# ============================================================
# Analysis loader: files that really cannot be read
# ============================================================

@pytest.mark.parametrize("folder_name, stem", NAMES)
@pytest.mark.parametrize("content", [b"", b"not an image at all"], ids=["empty", "junk"])
def test_unreadable_folder_image_is_reported_without_claiming_damage(
        tmp_path, folder_name, stem, content):
    folder = tmp_path / folder_name
    paths = _write_sequence(folder, stem, "png", _frames())
    paths[1].write_bytes(content)

    loader = ImageLoader(str(folder))
    try:
        assert loader.get_frame(0) is not None
        assert loader.get_frame(1) is None
        frames = loader.frames()
        next(frames)
        with pytest.raises(OSError) as caught:
            next(frames)
        message = str(caught.value)
        assert str(paths[1]) in message
        # The reader cannot tell damage from a locked, moved, or unsupported
        # file, so the message must not name one cause as fact.
        assert "破損" not in message
        assert "corrupt" not in message.lower()
        assert len(message.splitlines()) == 2
    finally:
        loader.close()


@pytest.mark.parametrize("folder_name, stem", NAMES)
def test_unreadable_single_image_file_has_no_frames(tmp_path, folder_name, stem):
    path = tmp_path / folder_name / f"{stem}.png"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not an image at all")

    loader = ImageLoader(str(path))
    try:
        assert loader.total_frames() == 0
        assert loader.get_frame(0) is None
        assert list(loader.frames()) == []
        with pytest.raises(ImagePageReadError) as caught:
            loader._opencv_multipage_page(0)
        assert caught.value.page_number == 1
    finally:
        loader.close()


# ============================================================
# Preprocessing stack
# ============================================================

@pytest.mark.parametrize("folder_name, stem", NAMES)
@pytest.mark.parametrize("ext", ["tif", "png", "bmp"])
def test_preprocess_stack_reads_image_folder(tmp_path, folder_name, stem, ext):
    frames = _frames()
    folder = tmp_path / folder_name
    _write_sequence(folder, stem, ext, frames)

    stack = ImageStack.from_path(folder)
    assert stack.shape == (3, HEIGHT, WIDTH)
    for index, expected in enumerate(frames):
        frame = stack.get_frame(index)
        assert frame.dtype == np.float32
        np.testing.assert_array_equal(frame, expected.astype(np.float32))


@pytest.mark.parametrize("folder_name, stem", NAMES)
def test_preprocess_stack_reads_folder_without_tifffile(monkeypatch, tmp_path, folder_name, stem):
    """The OpenCV route is also the TIFF reader when tifffile is not installed."""
    from src.preprocess import stack_io

    frames = _frames()
    folder = tmp_path / folder_name
    _write_sequence(folder, stem, "tif", frames)
    monkeypatch.setattr(stack_io, "tifffile", None)

    stack = ImageStack.from_path(folder)
    assert stack.shape == (3, HEIGHT, WIDTH)
    np.testing.assert_array_equal(stack.get_frame(2), frames[2].astype(np.float32))


@pytest.mark.parametrize("folder_name, stem", NAMES)
@pytest.mark.parametrize("lazy", [True, False])
def test_preprocess_stack_reads_multipage_tiff(tmp_path, folder_name, stem, lazy):
    frames = _frames(4)
    path = tmp_path / folder_name / f"{stem}.tif"
    path.parent.mkdir(parents=True)
    tifffile.imwrite(path, np.stack(frames), photometric="minisblack")

    stack = ImageStack.from_path(path, lazy=lazy)
    try:
        assert stack.shape == (4, HEIGHT, WIDTH)
        np.testing.assert_array_equal(stack.get_frame(3), frames[3].astype(np.float32))
    finally:
        # Release a possible memory map before pytest removes the folder.
        del stack


@pytest.mark.parametrize("folder_name, stem", NAMES)
@pytest.mark.parametrize("content", [b"", b"not an image at all"], ids=["empty", "junk"])
def test_preprocess_stack_reports_unreadable_image(tmp_path, folder_name, stem, content):
    folder = tmp_path / folder_name
    paths = _write_sequence(folder, stem, "png", _frames())
    paths[2].write_bytes(content)

    stack = ImageStack.from_path(folder)
    np.testing.assert_array_equal(stack.get_frame(0), _frames()[0].astype(np.float32))
    with pytest.raises(ValueError):
        stack.get_frame(2)


# ============================================================
# I0 background image
# ============================================================

@pytest.mark.parametrize("folder_name, stem", NAMES)
@pytest.mark.parametrize(
    "ext, dtype",
    [("png", np.uint8), ("png", np.uint16), ("bmp", np.uint8),
     ("tif", np.uint16), ("tif", np.float32)],
    ids=["png8", "png16", "bmp8", "tif16", "tif-float32"],
)
def test_i0_background_loads_from_named_path(tmp_path, folder_name, stem, ext, dtype):
    background = (np.arange(HEIGHT * WIDTH).reshape(HEIGHT, WIDTH) % 50 + 50).astype(dtype)
    path = tmp_path / folder_name / f"{stem}_背景.{ext}"
    _write_image(path, background)
    stack = np.stack([frame.astype(np.float32) for frame in _frames()])

    step = I0CorrectionStep(bg_path=str(path))
    corrected = step.apply(stack, {})

    assert corrected.shape == stack.shape
    np.testing.assert_allclose(
        corrected, stack / background.astype(np.float32)[None, ...], rtol=1e-6)
    single = step.apply(stack[1], {})
    np.testing.assert_allclose(single, corrected[1], rtol=1e-6)


@pytest.mark.parametrize("folder_name, stem", NAMES)
def test_i0_background_loads_tiff_without_tifffile(monkeypatch, tmp_path, folder_name, stem):
    from src.preprocess import stack_io

    background = (np.arange(HEIGHT * WIDTH).reshape(HEIGHT, WIDTH) % 50 + 50).astype(np.uint16)
    path = tmp_path / folder_name / f"{stem}_背景.tif"
    _write_image(path, background)
    monkeypatch.setattr(stack_io, "tifffile", None)
    monkeypatch.setattr(
        cv2, "imread",
        lambda *a, **kw: pytest.fail("the non-ASCII file name must not reach OpenCV"),
    )
    frame = _frames(1)[0].astype(np.float32)

    corrected = I0CorrectionStep(bg_path=str(path)).apply(frame, {})

    np.testing.assert_allclose(corrected, frame / background.astype(np.float32), rtol=1e-6)


@pytest.mark.parametrize("folder_name, stem", NAMES)
@pytest.mark.parametrize("content", [b"", b"not an image at all"], ids=["empty", "junk"])
def test_i0_background_reports_unreadable_image(tmp_path, folder_name, stem, content):
    path = tmp_path / folder_name / f"{stem}_背景.png"
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    frame = _frames(1)[0].astype(np.float32)

    with pytest.raises(ValueError):
        I0CorrectionStep(bg_path=str(path)).apply(frame, {})


# ============================================================
# Video
# ============================================================

def _write_mjpg_avi(path: Path, count: int = 3) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (WIDTH, HEIGHT), isColor=True)
    if not writer.isOpened():
        pytest.skip("Motion-JPEG AVI encoder is not available in this OpenCV build")
    try:
        for index in range(count):
            gray = np.full((HEIGHT, WIDTH), 40 + 60 * index, np.uint8)
            writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()


@pytest.mark.parametrize("folder_name, stem", NAMES)
def test_video_opens_from_named_path(tmp_path, folder_name, stem):
    """Video goes through VideoCapture, which accepts these names as given."""
    plain = tmp_path / "source.avi"
    _write_mjpg_avi(plain)
    path = tmp_path / folder_name / f"{stem}.avi"
    path.parent.mkdir(parents=True)
    shutil.move(str(plain), str(path))

    loader = ImageLoader(str(path))
    try:
        assert loader.mode == "video"
        assert loader.total_frames() == 3
        frame = loader.get_frame(1)
        assert frame is not None
        assert frame.shape[:2] == (HEIGHT, WIDTH)
        assert abs(float(frame.mean()) - 100.0) < 12.0
        assert len(list(loader.frames())) == 3
        meta = loader.get_video_metadata()
        assert (meta.n_frames, meta.width, meta.height) == (3, WIDTH, HEIGHT)
    finally:
        loader.close()

    stack = ImageStack.from_path(path)
    try:
        assert stack.shape == (3, HEIGHT, WIDTH)
        assert abs(float(stack.get_frame(2).mean()) - 160.0) < 12.0
    finally:
        stack.data.close()
