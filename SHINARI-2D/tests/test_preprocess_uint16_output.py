"""Test the 16-bit integer TIFF output of the I0 correction step.

Synthetic integer images are divided by a synthetic background through the
product's I0 correction step and written by the product's TIFF writers
(``src/preprocess/integer_output.py``). The tests check the scale rule, that
rint(Q * B / S) restores every pixel that is not counted as unrestorable, the
two counts of unrestorable pixels, the TIFF layout, the conditions that stop
the option and the cases that ignore it, the batch, CLI and analysis-cache
paths, the analysis results, and that float32 output with the option off
keeps its bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import re
import subprocess
import sys
import textwrap
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
import tifffile

import src.i18n as i18n
from src.core import imaging
from src.core.io_handler import (
    ANALYSIS_INPUT_LEGACY_UINT8,
    ANALYSIS_INPUT_NATIVE,
    ImageLoader,
)
from src.gui import user_errors
from src.preprocess import stack_io
from src.preprocess.batch import (
    ERROR_INTEGER_OUTPUT_INPUT_TYPE,
    ERROR_INTEGER_OUTPUT_MULTIPLE_I0,
    ERROR_INTEGER_OUTPUT_OTHER_STEP,
    INTEGER_OUTPUT_ERROR_KINDS,
    BatchTask,
    _known_error_kind,
    run_batch,
    run_batch_parallel,
)
from src.preprocess.exporters import (
    TiffFolderWriter,
    TiffStackWriter,
    _display_range_description,
)
from src.preprocess.integer_output import (
    IntegerOutputPlan,
    IntegerOutputUnavailableError,
    check_static_conditions,
    encode_uint16,
    integer_input_frames,
    pipeline_output_dtype,
    plan_for_stack,
    resolve_integer_output,
    scale_for_background,
)
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.stack_io import ImageDecoderUnavailableError, ImageStack
from src.preprocess.steps import (
    BCAdjustStep,
    CLAHEStep,
    FixedPatternRemovalStep,
    GaussianBlurStep,
    I0CorrectionStep,
    LogTransformStep,
    OutlierRemovalStep,
    TemporalAverageStep,
)

_ROOT = Path(__file__).resolve().parent.parent
_ERR = IntegerOutputUnavailableError
_CJK = re.compile(r"[ぁ-んァ-ヶ一-龥]")


# ============================================================
# Helpers
# ============================================================

def _write_background(path: Path, values) -> Path:
    tifffile.imwrite(str(path), np.asarray(values, dtype=np.float32))
    return path


def _write_folder(folder: Path, frames) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        tifffile.imwrite(str(folder / f"Img{index:06d}.tif"), frame)
    return folder


def _pipeline(bg_path, *others, save: bool = True, i0_enabled: bool = True) -> ProcessingPipeline:
    i0 = I0CorrectionStep(bg_path=str(bg_path), save_uint16=save)
    i0.enabled = i0_enabled
    return ProcessingPipeline([i0, *others])


def _restore(stored: np.ndarray, background, scale: int) -> np.ndarray:
    """rint(Q * B / S) in float64, which is exact for these magnitudes."""
    return np.rint(
        stored.astype(np.float64) * np.asarray(background, dtype=np.float64) / scale
    )


def _folder_frames(folder: Path) -> list:
    return [tifffile.imread(str(path)) for path in sorted(Path(folder).glob("Img*.tif"))]


def _run_one(pipeline, source: Path, **outputs):
    [result] = run_batch(pipeline, [BatchTask(name="series", input_path=source, **outputs)])
    return result


def _invalid_mask(background) -> np.ndarray:
    background = np.asarray(background, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio_of_max = np.float32(65535) / background
        return ~(np.isfinite(background) & (background > 0) & np.isfinite(ratio_of_max))


def _counting_case(tmp_path: Path, n_frames: int = 3):
    """A background with 2 background pixels and 1 pixel that clips in the first frame.

    Returns (bg_path, source, frames, background, expected) where expected holds
    the scale and the two counts.
    """
    rng = np.random.default_rng(3)
    background = rng.uniform(300.0, 1000.0, size=(12, 16)).astype(np.float32)
    background[0, 0] = 0.0
    background[0, 1] = np.nan
    background[5, 7] = 1.0  # ratio = I, far above 65535 / 1024
    frames = [rng.integers(0, 1024, size=(12, 16), dtype=np.uint16) for _ in range(n_frames)]
    frames[0][5, 7] = 900
    for frame in frames[1:]:
        frame[5, 7] = 50  # 50 * 1024 = 51200 still fits
    bg_path = _write_background(tmp_path / "bg.tif", background)
    source = _write_folder(tmp_path / "raw", frames)
    expected = {"scale": 1024, "background_invalid_pixels": 2, "clipped_pixels": 1, "clipped_frames": 1}
    return bg_path, source, frames, background, expected


def _output_entries(folder: Path) -> list:
    """Outputs and staging left in a destination; the transactions' lock file stays by design."""
    if not folder.exists():
        return []
    return sorted(
        path.name for path in folder.iterdir()
        if path.name != ".shinari-output-transactions.lock"
    )


# ============================================================
# Scale rule and background conditions
# ============================================================

@pytest.mark.parametrize(
    "background_max, scale",
    [(743.94, 1024), (1013, 1024), (1014, 2048), (4095, 8192), (16220, 16384), (0.5, 1)],
)
def test_scale_from_background(tmp_path, background_max, scale):
    assert scale_for_background(background_max) == scale
    background = np.full((4, 6), min(0.25, background_max), dtype=np.float32)
    background[1, 2] = background_max
    plan = check_static_conditions(_pipeline(_write_background(tmp_path / "bg.tif", background)))
    assert plan is not None
    assert plan.scale == scale
    assert isinstance(plan.scale, int) and plan.scale >= 1
    assert plan.background_max == pytest.approx(float(np.float32(background_max)))


@pytest.mark.parametrize(
    "values, reason",
    [
        ([16221.0, 5.0], _ERR.REASON_BACKGROUND_TOO_LARGE),
        ([0.0, -3.0], _ERR.REASON_BACKGROUND_NO_POSITIVE),
        ([np.nan, np.inf], _ERR.REASON_BACKGROUND_NO_POSITIVE),
        ([np.nan, -np.inf], _ERR.REASON_BACKGROUND_NO_POSITIVE),
    ],
)
def test_scale_rejects_background(tmp_path, values, reason):
    background = np.array([values] * 3, dtype=np.float32)
    pipeline = _pipeline(_write_background(tmp_path / "bg.tif", background))
    with pytest.raises(IntegerOutputUnavailableError) as caught:
        check_static_conditions(pipeline)
    assert caught.value.reason == reason
    if reason == _ERR.REASON_BACKGROUND_TOO_LARGE:
        assert caught.value.background_max == 16221.0
    with pytest.raises(IntegerOutputUnavailableError) as direct:
        scale_for_background(float(np.max(background, where=np.isfinite(background), initial=-np.inf)))
    assert direct.value.reason == reason


def test_plan_follows_a_background_replaced_under_the_same_name(tmp_path):
    """The digest names the background that the ratios were divided by.

    A window keeps its pipeline, and with it the I0 correction's cached
    background, while the user saves a new background under the same name.
    The file keeps its size, and here also its modification time, so only
    its content shows the change.
    """
    rng = np.random.default_rng(11)
    old = rng.uniform(200.0, 700.0, size=(8, 10)).astype(np.float32)
    new = rng.uniform(200.0, 900.0, size=(8, 10)).astype(np.float32)
    bg_path = _write_background(tmp_path / "bg.tif", old)
    frames = [rng.integers(0, 1024, size=(8, 10), dtype=np.uint16) for _ in range(2)]
    source = _write_folder(tmp_path / "raw", frames)
    pipeline = _pipeline(bg_path)
    first = _run_one(pipeline, source, output_tiff_folder=tmp_path / "first")
    assert first.status == "ok", first.message
    before = os.stat(bg_path)
    _write_background(bg_path, new)
    os.utime(bg_path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert os.stat(bg_path).st_size == before.st_size
    assert os.stat(bg_path).st_mtime_ns == before.st_mtime_ns

    second = _run_one(pipeline, source, output_tiff_folder=tmp_path / "second")
    assert second.status == "ok", second.message
    digest = hashlib.sha256(bg_path.read_bytes()).hexdigest()
    paths = sorted((tmp_path / "second").glob("Img*.tif"))
    assert len(paths) == len(frames)
    for path, frame in zip(paths, frames):
        with tifffile.TiffFile(str(path)) as tif:
            fields = json.loads(tif.pages[0].description)
            stored = tif.pages[0].asarray()
        assert fields["shinari_background_sha256"] == digest
        np.testing.assert_array_equal(_restore(stored, new, fields["shinari_value_scale"]), frame)

    # The analysis cache and the CLI start check read the same way: a plan made
    # after the change describes the new file, and the division uses it too.
    [i0] = pipeline.steps
    plan = check_static_conditions(pipeline)
    assert plan.background_sha256 == digest
    assert plan.background_max == pytest.approx(float(new.max()))
    np.testing.assert_array_equal(i0.background_image(), new)


def test_background_near_zero_counted(tmp_path):
    """A positive background value too close to 0 to divide by is a background pixel."""
    background = np.full((4, 6), 600.0, dtype=np.float32)
    background[1, 2] = 1.0e-35   # 65535 / value overflows float32
    background[2, 3] = 1.0e-30   # 65535 / value is finite: an ordinary clipped pixel
    frames = [np.full((4, 6), 400, np.uint16), np.full((4, 6), 0, np.uint16)]
    source = _write_folder(tmp_path / "raw", frames)
    result = _run_one(
        _pipeline(_write_background(tmp_path / "bg.tif", background)), source,
        output_tiff_folder=tmp_path / "out",
    )
    assert result.status == "ok", result.message
    assert result.background_invalid_pixels == 1
    assert (result.clipped_pixels, result.clipped_frames) == (1, 1)
    invalid = _invalid_mask(background)
    assert invalid[1, 2] and int(invalid.sum()) == 1
    stored = _folder_frames(tmp_path / "out")
    assert stored[0][1, 2] == 0 and stored[1][1, 2] == 0
    assert stored[0][2, 3] == 65535
    keep = ~invalid
    keep[2, 3] = False
    for values, frame in zip(stored, frames):
        np.testing.assert_array_equal(
            _restore(values, background, result.value_scale)[keep], frame[keep])


# ============================================================
# Every countable pixel is restored
# ============================================================

def test_roundtrip_all_counts(tmp_path):
    counts = np.arange(1024, dtype=np.uint16)
    rows = np.concatenate([
        np.arange(128, 1014, dtype=np.float64),          # integers 128..1013
        np.arange(128, 1013, dtype=np.float64) + 0.37,   # fractions
        np.arange(128, 1013, dtype=np.float64) + 0.93,
        [1013.5, 1013.75],                                # B / S up to 0.99
    ]).astype(np.float32)
    background = np.repeat(rows[:, None], counts.size, axis=1)
    frame = np.repeat(counts[None, :], rows.size, axis=0)
    source = _write_folder(tmp_path / "raw", [frame])
    result = _run_one(
        _pipeline(_write_background(tmp_path / "bg.tif", background)), source,
        output_tiff_folder=tmp_path / "out",
    )
    assert result.status == "ok", result.message
    assert (result.value_scale, result.background_invalid_pixels, result.clipped_pixels) == (1024, 0, 0)
    [stored] = _folder_frames(tmp_path / "out")
    assert stored.dtype == np.uint16
    assert int(np.count_nonzero(_restore(stored, background, 1024) != frame)) == 0


def test_roundtrip_12bit(tmp_path):
    counts = np.arange(4096, dtype=np.uint16)
    rows = np.concatenate([
        np.arange(400, 4001, 9, dtype=np.float64),
        np.linspace(400.2, 3999.7, 200),
        [4000.0],
    ]).astype(np.float32)
    background = np.repeat(rows[:, None], counts.size, axis=1)
    frame = np.repeat(counts[None, :], rows.size, axis=0)
    source = _write_folder(tmp_path / "raw", [frame])
    result = _run_one(
        _pipeline(_write_background(tmp_path / "bg.tif", background)), source,
        output_tiff_folder=tmp_path / "out",
    )
    assert result.status == "ok", result.message
    assert result.value_scale == 4096
    [stored] = _folder_frames(tmp_path / "out")
    assert int(np.count_nonzero(_restore(stored, background, 4096) != frame)) == 0


def test_background_invalid_counted(tmp_path):
    background = np.full((6, 8), 500.0, dtype=np.float32)
    background[0, 0] = 0.0
    background[1, 1] = -5.0
    background[2, 2] = np.nan
    background[3, 3] = np.inf
    invalid = _invalid_mask(background)
    frames = [np.full((6, 8), 300, np.uint16), np.full((6, 8), 1000, np.uint16)]
    source = _write_folder(tmp_path / "raw", frames)
    result = _run_one(
        _pipeline(_write_background(tmp_path / "bg.tif", background)), source,
        output_tiff_folder=tmp_path / "out",
    )
    assert result.status == "ok", result.message
    assert result.background_invalid_pixels == 4
    assert (result.clipped_pixels, result.clipped_frames) == (0, 0)
    scale = result.value_scale
    for stored, frame in zip(_folder_frames(tmp_path / "out"), frames):
        assert np.all(stored[invalid] == 0)
        restored = _restore(stored, np.where(invalid, 0.0, background), scale)
        np.testing.assert_array_equal(restored[~invalid], frame[~invalid])

    # Background pixels are counted once per frame in the plan, never as clipped.
    plan = IntegerOutputPlan(
        scale=1024, background_max=500.0, invalid_mask=invalid,
        background_invalid_pixels=int(invalid.sum()), background_sha256="0" * 64,
    )
    ratio = np.full((6, 8), 0.5, dtype=np.float32)
    ratio[invalid] = 1.0e6
    ratio[5, 7] = 1.0e6
    stored, clipped = encode_uint16(ratio, plan)
    assert clipped == 1
    assert stored[5, 7] == 65535


def test_clipping_counted(tmp_path):
    background = np.full((5, 7), 1000.0, dtype=np.float32)
    background[2, 3] = 1.0
    frames = [np.full((5, 7), 200, np.uint16), np.full((5, 7), 200, np.uint16)]
    frames[1][2, 3] = 0
    source = _write_folder(tmp_path / "raw", frames)
    result = _run_one(
        _pipeline(_write_background(tmp_path / "bg.tif", background)), source,
        output_tiff_folder=tmp_path / "out",
    )
    assert result.status == "ok", result.message
    assert result.value_scale == 1024
    assert (result.background_invalid_pixels, result.clipped_pixels, result.clipped_frames) == (0, 1, 1)
    stored = _folder_frames(tmp_path / "out")
    assert stored[0][2, 3] == 65535
    assert stored[1][2, 3] == 0
    keep = np.ones((5, 7), bool)
    keep[2, 3] = False
    for values, frame in zip(stored, frames):
        np.testing.assert_array_equal(_restore(values, background, 1024)[keep], frame[keep])


# ============================================================
# TIFF layout
# ============================================================

def test_folder_writer_uint16_format(tmp_path):
    bg_path, source, frames, _background, expected = _counting_case(tmp_path)
    result = _run_one(_pipeline(bg_path), source, output_tiff_folder=tmp_path / "out")
    assert result.status == "ok", result.message
    digest = hashlib.sha256(bg_path.read_bytes()).hexdigest()
    files = sorted((tmp_path / "out").iterdir())
    assert [path.name for path in files] == [f"Img{i:06d}.tif" for i in range(len(frames))]
    for path in files:
        with tifffile.TiffFile(str(path)) as tif:
            page = tif.pages[0]
            assert page.dtype == np.uint16
            assert int(page.compression) == 8
            # No horizontal-differencing predictor (ImageJ 1.53e ignores it).
            assert 317 not in page.tags or int(page.tags[317].value) == 1
            assert int(page.predictor) == 1
            assert len(tif.pages) == 1
            fields = json.loads(page.description)
            stored = page.asarray()
        assert fields["shinari_value_scale"] == expected["scale"]
        assert fields["shinari_background_sha256"] == digest
        assert str(bg_path.parent) not in page.description
        decoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        assert decoded is not None and decoded.dtype == np.uint16
        np.testing.assert_array_equal(decoded, stored)


def test_stack_writer_uint16_one_series(tmp_path):
    bg_path, source, frames, _background, expected = _counting_case(tmp_path, n_frames=5)
    out = tmp_path / "out" / "series.tif"
    result = _run_one(_pipeline(bg_path, BCAdjustStep()), source, output_tiff=out)
    assert result.status == "ok", result.message
    with tifffile.TiffFile(str(out)) as tif:
        assert tif.is_bigtiff
        assert len(tif.series) == 1
        assert len(tif.pages) == 5
        assert all(int(page.compression) == 8 and int(page.predictor) == 1 for page in tif.pages)
        fields = json.loads(tif.pages[0].description)
        assert fields["shinari_value_scale"] == expected["scale"]
        assert not tif.pages[1].description
    stored = tifffile.imread(str(out))
    assert stored.shape == (5, 12, 16) and stored.dtype == np.uint16

    stack = ImageStack.from_path(out)
    try:
        assert stack.n_frames == 5
        for index in range(5):
            np.testing.assert_array_equal(stack.get_frame(index), stored[index].astype(np.float32))
    finally:
        stack.close()

    loader = ImageLoader(str(out))
    try:
        assert loader.total_frames() == 5
        for index in range(5):
            frame = loader.get_analysis_frame(index, mode=ANALYSIS_INPUT_NATIVE)
            np.testing.assert_array_equal(frame, stored[index].astype(np.float32))
    finally:
        loader.close()

    ok, pages = cv2.imreadmulti(str(out), flags=cv2.IMREAD_UNCHANGED)
    assert ok and len(pages) == 5
    for index, page in enumerate(pages):
        np.testing.assert_array_equal(page, stored[index])


def test_multipage_compressed_lazy(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    frames = rng.integers(0, 1000, size=(4, 10, 12), dtype=np.uint16)
    path = tmp_path / "stack.tif"
    with tifffile.TiffWriter(str(path), bigtiff=True) as writer:
        for frame in frames:
            writer.write(frame, photometric="minisblack", compression="zlib",
                         predictor=2, metadata=None)
        # A reduced-resolution page: listed in TiffFile.pages, not in series[0].
        writer.write(frames[0][::2, ::2], photometric="minisblack", compression="zlib",
                     subfiletype=1, metadata=None)
    with tifffile.TiffFile(str(path)) as tif:
        assert len(tif.pages) == 5
        assert tif.series[0].shape == (4, 10, 12)

    def no_full_read(*_args, **_kwargs):
        raise AssertionError("the whole stack must not be read")

    monkeypatch.setattr(stack_io.tifffile, "imread", no_full_read)
    stack = ImageStack.from_path(path)
    try:
        assert stack.lazy is True
        assert not isinstance(stack.data, np.ndarray)
        assert stack.shape == (4, 10, 12)
        np.testing.assert_array_equal(stack.get_frame(2), frames[2].astype(np.float32))
        assert stack.frame_format(3) == (np.dtype(np.uint16), 1)
    finally:
        stack.close()
    monkeypatch.undo()
    path.unlink()  # the file is no longer open
    assert not path.exists()

    # A multi-channel stack is rejected as a full read would reject it.
    four = tmp_path / "tcyx.tif"
    tifffile.imwrite(str(four), rng.integers(0, 9, size=(2, 2, 8, 8), dtype=np.uint16),
                     photometric="minisblack", compression="zlib", metadata={"axes": "TCYX"})
    for lazy in (True, False):
        with pytest.raises(ValueError, match="Unexpected TIFF shape"):
            ImageStack.from_path(four, lazy=lazy)

    # A missing decoder is still reported when the stack is opened.
    lzw = tmp_path / "lzw.tif"
    with tifffile.TiffWriter(str(lzw)) as writer:
        for frame in frames[:2]:
            writer.write(frame, photometric="minisblack", compression="lzw", metadata=None)
    original = type(tifffile.TIFF.DECOMPRESSORS).__getitem__

    def missing(self, key):
        if key == 5:
            raise KeyError("<COMPRESSION.LZW: 5> requires the 'imagecodecs' package")
        return original(self, key)

    monkeypatch.setattr(type(tifffile.TIFF.DECOMPRESSORS), "__getitem__", missing)
    with pytest.raises(ImageDecoderUnavailableError):
        ImageStack.from_path(lzw, lazy=True)


def test_display_range_scaled(tmp_path):
    plan = IntegerOutputPlan(
        scale=1024, background_max=1000.0, invalid_mask=np.zeros((2, 3), bool),
        background_invalid_pixels=0, background_sha256="ab" * 32,
    )
    fields = json.loads(_display_range_description((0.1, 0.9), plan))
    assert fields == {
        "shinari_display_min": 102.4,
        "shinari_display_max": 921.6,
        "shinari_value_scale": 1024,
        "shinari_background_sha256": "ab" * 32,
    }
    assert json.loads(_display_range_description(None, plan)) == {
        "shinari_value_scale": 1024, "shinari_background_sha256": "ab" * 32,
    }
    # Without a plan the description is the same text as before.
    assert _display_range_description((0.1, 0.9)) == json.dumps(
        {"shinari_display_min": 0.1, "shinari_display_max": 0.9}
    )
    assert _display_range_description((0.9, 0.1)) is None
    with TiffFolderWriter(tmp_path / "folder") as writer:
        writer.set_integer_output(plan)
        writer.set_display_range(0.1, 0.9)
        writer.write_frame(0, np.full((2, 3), 0.5, dtype=np.float32))
    with tifffile.TiffFile(str(tmp_path / "folder" / "Img000000.tif")) as tif:
        embedded = json.loads(tif.pages[0].description)
        stored = tif.pages[0].asarray()
    assert (embedded["shinari_display_min"], embedded["shinari_display_max"]) == (102.4, 921.6)
    assert np.all(stored == 512)


# ============================================================
# Option off keeps the float32 bytes
# ============================================================

def _reference_stack(path: Path, frames, display_range) -> None:
    """The 1.26.4 TiffStackWriter calls, written directly with tifffile."""
    with tifffile.TiffWriter(str(path), bigtiff=True) as writer:
        for index, frame in enumerate(frames):
            kw = {}
            if index == 0 and display_range is not None:
                kw["description"] = json.dumps(
                    {"shinari_display_min": float(display_range[0]),
                     "shinari_display_max": float(display_range[1])}
                )
            writer.write(np.asarray(frame, dtype=np.float32), photometric="minisblack",
                         contiguous=True, **kw)


def _reference_folder(folder: Path, frames, display_range) -> None:
    """The 1.26.4 TiffFolderWriter calls, written directly with tifffile."""
    folder.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        kw = {}
        if display_range is not None:
            kw["description"] = json.dumps(
                {"shinari_display_min": float(display_range[0]),
                 "shinari_display_max": float(display_range[1])}
            )
        tifffile.imwrite(str(folder / f"Img{index:06d}.tif"),
                         np.asarray(frame, dtype=np.float32), photometric="minisblack", **kw)


def _assert_same_files(first: Path, second: Path) -> None:
    if first.is_dir():
        names = sorted(path.name for path in first.iterdir())
        assert names == sorted(path.name for path in second.iterdir())
        for name in names:
            assert (first / name).read_bytes() == (second / name).read_bytes(), name
    else:
        assert first.read_bytes() == second.read_bytes()


@pytest.mark.parametrize("display_range", [None, (0.2, 0.8)])
def test_option_off_is_byte_identical(tmp_path, display_range):
    rng = np.random.default_rng(9)
    frames = [rng.uniform(0.0, 1.5, size=(9, 11)).astype(np.float32) for _ in range(3)]
    frames.append(rng.integers(0, 255, size=(9, 11), dtype=np.uint8))
    for explicit_none in (False, True):
        run = tmp_path / f"run_{explicit_none}"
        with TiffStackWriter(run / "stack.tif") as stack_writer, \
                TiffFolderWriter(run / "folder") as folder_writer:
            for writer in (stack_writer, folder_writer):
                if explicit_none:
                    writer.set_integer_output(None)
                if display_range is not None:
                    writer.set_display_range(*display_range)
            for index, frame in enumerate(frames):
                stack_writer.write_frame(index, frame)
                folder_writer.write_frame(index, frame)
        _reference_stack(run / "ref_stack.tif", frames, display_range)
        _reference_folder(run / "ref_folder", frames, display_range)
        _assert_same_files(run / "stack.tif", run / "ref_stack.tif")
        _assert_same_files(run / "folder", run / "ref_folder")

    # The whole batch path with the option off: I0 correction and display range.
    background = rng.uniform(200.0, 900.0, size=(9, 11)).astype(np.float32)
    raw = [rng.integers(0, 1024, size=(9, 11), dtype=np.uint16) for _ in range(3)]
    bg_path = _write_background(tmp_path / "bg.tif", background)
    source = _write_folder(tmp_path / "raw", raw)
    pipeline = _pipeline(bg_path, BCAdjustStep(), save=False)
    result = _run_one(pipeline, source, output_tiff=tmp_path / "out" / "s.tif",
                      output_tiff_folder=tmp_path / "out" / "s_folder")
    assert result.status == "ok", result.message
    assert result.value_scale is None
    ratios = [pipeline.apply_single(frame.astype(np.float32), {}) for frame in raw]
    measured = (result.bc_min, result.bc_max)
    _reference_stack(tmp_path / "ref.tif", ratios, measured)
    _reference_folder(tmp_path / "ref_folder", ratios, measured)
    _assert_same_files(tmp_path / "out" / "s.tif", tmp_path / "ref.tif")
    _assert_same_files(tmp_path / "out" / "s_folder", tmp_path / "ref_folder")


def test_i0_to_dict_and_strict_bool(tmp_path):
    off = I0CorrectionStep(bg_path="C:/bg.tif")
    assert off.to_dict() == {"bg_path": "C:/bg.tif"}
    on = I0CorrectionStep(bg_path="C:/bg.tif", save_uint16=True)
    assert on.to_dict() == {"bg_path": "C:/bg.tif", "save_uint16": True}
    assert I0CorrectionStep.from_dict({"bg_path": "x", "save_uint16": True}).save_uint16 is True
    for value in ("false", "true", "True", 1, 0, None, [], {}):
        assert I0CorrectionStep.from_dict({"bg_path": "x", "save_uint16": value}).save_uint16 is False
    assert I0CorrectionStep.from_dict({"bg_path": "x"}).save_uint16 is False
    # An existing pipeline's JSON, and so its preset and cache hashes, stay the same.
    legacy = {"schema_version": "1.0", "steps": [
        {"name": "i0_correction", "enabled": True, "params": {"bg_path": "C:/bg.tif"}},
    ]}
    restored = ProcessingPipeline.from_dict(legacy)
    assert restored.to_dict() == legacy
    assert imaging.pipeline_sha256(restored.to_json()) == imaging.pipeline_sha256(json.dumps(legacy))
    on_json = ProcessingPipeline([on]).to_json()
    assert ProcessingPipeline.from_json(on_json).steps[0].save_uint16 is True
    assert pipeline_output_dtype(ProcessingPipeline([on])) == "uint16"
    assert pipeline_output_dtype(ProcessingPipeline([off])) == "float32"
    assert imaging.requested_output_dtype(on_json) == "uint16"
    assert imaging.requested_output_dtype(restored.to_json()) == "float32"
    assert imaging.requested_output_dtype("not json") == "float32"
    # The cache check reads the JSON directly; it must agree with the built steps.
    for enabled, value in ((True, True), (False, True), (None, True), (True, "true"), (True, 1)):
        entry = {"name": "i0_correction", "params": {"bg_path": "x", "save_uint16": value}}
        if enabled is not None:
            entry["enabled"] = enabled
        text = json.dumps({"schema_version": "1.0", "steps": [entry]})
        assert imaging.requested_output_dtype(text) == pipeline_output_dtype(
            ProcessingPipeline.from_json(text))


# ============================================================
# Conditions that stop the option, and cases that ignore it
# ============================================================

_OTHER_STEPS = [
    GaussianBlurStep(),
    OutlierRemovalStep(),
    TemporalAverageStep(),
    LogTransformStep(),
    CLAHEStep(),
    FixedPatternRemovalStep(),
]


@pytest.mark.parametrize("other", _OTHER_STEPS, ids=[step.name for step in _OTHER_STEPS])
def test_unavailable_reasons_other_steps(tmp_path, other):
    bg_path, source, _frames, _background, _expected = _counting_case(tmp_path)
    pipeline = _pipeline(bg_path, other, BCAdjustStep())
    with pytest.raises(IntegerOutputUnavailableError) as caught:
        check_static_conditions(pipeline)
    assert caught.value.reason == _ERR.REASON_OTHER_STEP
    assert caught.value.step_name == other.name
    out = tmp_path / "out"
    result = _run_one(pipeline, source, output_tiff=out / "s.tif", output_tiff_folder=out / "s_f")
    assert result.status == "failed"
    assert result.error_kind == ERROR_INTEGER_OUTPUT_OTHER_STEP
    assert result.n_frames_written == 0
    assert _output_entries(out) == []
    # A disabled step does not count.
    other_disabled = type(other)()
    other_disabled.enabled = False
    assert check_static_conditions(_pipeline(bg_path, other_disabled)) is not None


def test_unavailable_reasons(tmp_path):
    bg_path, source, frames, _background, _expected = _counting_case(tmp_path)

    two = ProcessingPipeline([
        I0CorrectionStep(bg_path=str(bg_path), save_uint16=True),
        I0CorrectionStep(bg_path=str(bg_path)),
    ])
    with pytest.raises(IntegerOutputUnavailableError) as caught:
        check_static_conditions(two)
    assert caught.value.reason == _ERR.REASON_MULTIPLE_I0
    result = _run_one(two, source, output_tiff=tmp_path / "out2" / "s.tif")
    assert (result.status, result.error_kind) == ("failed", ERROR_INTEGER_OUTPUT_MULTIPLE_I0)
    assert _output_entries(tmp_path / "out2") == []

    pipeline = _pipeline(bg_path)
    assert resolve_integer_output(pipeline, np.uint16, 1) is not None
    assert resolve_integer_output(pipeline, np.dtype(">u2"), 1) is not None
    assert resolve_integer_output(pipeline, np.uint8, 1) is not None
    for dtype, channels in ((np.float32, 1), (np.int16, 1), (np.bool_, 1), (np.uint8, 3), (np.uint16, 4)):
        with pytest.raises(IntegerOutputUnavailableError) as caught:
            resolve_integer_output(pipeline, dtype, channels)
        assert caught.value.reason == _ERR.REASON_INPUT_TYPE

    float_source = _write_folder(tmp_path / "float_raw", [frame.astype(np.float32) for frame in frames])
    colour_source = tmp_path / "colour_raw"
    colour_source.mkdir()
    for index, frame in enumerate(frames):
        colour = np.dstack([(frame // 4).astype(np.uint8)] * 3)
        assert cv2.imwrite(str(colour_source / f"Img{index:06d}.png"), colour)
    for name, series in (("float", float_source), ("colour", colour_source)):
        out = tmp_path / f"out_{name}"
        result = _run_one(pipeline, series, output_tiff=out / "s.tif", output_tiff_folder=out / "s_f")
        assert (result.status, result.error_kind) == ("failed", ERROR_INTEGER_OUTPUT_INPUT_TYPE), name
        assert _output_entries(out) == [], name


def test_mixed_dtype_folder_stops(tmp_path):
    bg_path, _source, frames, _background, _expected = _counting_case(tmp_path, n_frames=4)
    mixed = [frames[0], frames[1], frames[2].astype(np.float32), frames[3]]
    source = _write_folder(tmp_path / "mixed", mixed)
    pipeline = _pipeline(bg_path)

    stack = ImageStack.from_path(source)
    try:
        plan = plan_for_stack(pipeline, stack)
        assert plan is not None
        guarded = integer_input_frames(stack, plan)
        assert guarded.n_frames == 4
        guarded.get_frame(1)
        with pytest.raises(IntegerOutputUnavailableError) as caught:
            guarded.get_frame(2)
        assert caught.value.reason == _ERR.REASON_INPUT_TYPE
        assert caught.value.frame_index == 2
        assert stack.frame_format(2) == (np.dtype(np.float32), 1)
    finally:
        stack.close()

    out = tmp_path / "out"
    result = _run_one(pipeline, source, output_tiff=out / "s.tif", output_tiff_folder=out / "s_f")
    assert (result.status, result.error_kind) == ("failed", ERROR_INTEGER_OUTPUT_INPUT_TYPE)
    assert result.n_frames_written == 2
    assert _output_entries(out) == []


def test_ignored_cases(tmp_path):
    bg_path, source, frames, _background, _expected = _counting_case(tmp_path)
    # A disabled I0 correction ignores its option: float32 output.
    disabled = _pipeline(bg_path, BCAdjustStep(), i0_enabled=False)
    assert pipeline_output_dtype(disabled) == "float32"
    assert check_static_conditions(disabled) is None
    result = _run_one(disabled, source, output_tiff_folder=tmp_path / "out_disabled")
    assert result.status == "ok", result.message
    assert result.value_scale is None
    assert _folder_frames(tmp_path / "out_disabled")[0].dtype == np.float32

    # An AVI alone ignores the option, even for an input it would reject.
    float_source = _write_folder(tmp_path / "float_raw", [frame.astype(np.float32) for frame in frames])
    pipeline = _pipeline(bg_path, BCAdjustStep())
    avi = tmp_path / "out_avi" / "s.avi"
    [avi_result] = run_batch(pipeline, [BatchTask(name="s", input_path=float_source, output_avi=avi)], fps=10.0)
    assert avi_result.status == "ok", avi_result.message
    assert avi.exists() and avi.stat().st_size > 0
    assert avi_result.value_scale is None


def test_allowed_with_bc_adjust(tmp_path):
    bg_path, source, _frames, _background, expected = _counting_case(tmp_path)
    pipeline = _pipeline(bg_path, BCAdjustStep())
    result = _run_one(pipeline, source, output_tiff_folder=tmp_path / "out")
    assert result.status == "ok", result.message
    assert result.value_scale == expected["scale"]
    with tifffile.TiffFile(str(tmp_path / "out" / "Img000000.tif")) as tif:
        assert tif.pages[0].dtype == np.uint16
        fields = json.loads(tif.pages[0].description)
    assert fields["shinari_display_min"] == float(result.bc_min) * expected["scale"]
    assert fields["shinari_display_max"] == float(result.bc_max) * expected["scale"]


# ============================================================
# Batch, CLI and analysis cache
# ============================================================

def test_batch_parallel_counts(tmp_path):
    bg_path, source_a, frames, _background, expected = _counting_case(tmp_path)
    source_b = _write_folder(tmp_path / "raw_b", frames)
    pipeline = _pipeline(bg_path, BCAdjustStep())
    tasks = [
        BatchTask(name="a", input_path=source_a, output_tiff=tmp_path / "out" / "a.tif"),
        BatchTask(name="b", input_path=source_b, output_tiff=tmp_path / "out" / "b.tif"),
    ]
    results = run_batch_parallel(pipeline, tasks, max_workers=2)
    assert sorted(result.task.name for result in results) == ["a", "b"]
    for result in results:
        assert result.status == "ok", result.message
        assert result.value_scale == expected["scale"]
        assert result.background_invalid_pixels == expected["background_invalid_pixels"]
        assert result.clipped_pixels == expected["clipped_pixels"]
        assert result.clipped_frames == expected["clipped_frames"]
    np.testing.assert_array_equal(
        tifffile.imread(str(tmp_path / "out" / "a.tif")),
        tifffile.imread(str(tmp_path / "out" / "b.tif")),
    )


@pytest.mark.parametrize("reason, kind", sorted(INTEGER_OUTPUT_ERROR_KINDS.items()))
def test_batch_error_kinds(tmp_path, reason, kind):
    error = IntegerOutputUnavailableError("raw English detail", reason=reason)
    assert _known_error_kind(error) == kind
    try:
        raise RuntimeError("wrapper") from error
    except RuntimeError as wrapped:
        assert _known_error_kind(wrapped) == kind
    background = np.full((4, 4), 20000.0 if reason == _ERR.REASON_BACKGROUND_TOO_LARGE else 500.0,
                         dtype=np.float32)
    pipeline = _pipeline(_write_background(tmp_path / "bg.tif", background), GaussianBlurStep())
    message = user_errors.integer_output_failure_message(kind, pipeline)
    generic = user_errors.user_error_message(RuntimeError(), context=user_errors.GENERAL)
    assert message is not None and message != generic
    assert message.count("\n") == 1
    assert "raw English detail" not in message
    if reason == _ERR.REASON_OTHER_STEP:
        assert "ガウシアンブラー" in message
    if reason == _ERR.REASON_BACKGROUND_TOO_LARGE:
        assert "20000" in message
    assert user_errors.integer_output_failure_message("output_changed", pipeline) is None


def _import_cli():
    for entry in (str(_ROOT), str(_ROOT / "scripts")):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    import preprocess_batch

    return preprocess_batch


def test_cli_uint16(tmp_path, monkeypatch, capsys, caplog):
    batch_cli = _import_cli()
    monkeypatch.setattr(batch_cli.signal, "signal", lambda *_args: None)
    monkeypatch.setenv("COLUMNS", "120")
    assert "32-bit TIFF" not in batch_cli.build_parser().format_help()
    assert "32-bit TIFF" not in (batch_cli.__doc__ or "")

    bg_path, source, frames, _background, expected = _counting_case(tmp_path)
    series = tmp_path / "series_a"
    source.rename(series)
    preset = tmp_path / "preset.json"
    preset.write_text(_pipeline(bg_path, BCAdjustStep()).to_json(), encoding="utf-8")
    out = tmp_path / "out"
    code = batch_cli.main(["--preset", str(preset), "--inputs", str(series),
                           "--output-dir", str(out), "--no-avi"])
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert f"16-bit integers: stored value / {expected['scale']} = ratio to the flat-field image" in printed
    assert (f"{expected['background_invalid_pixels']} per frame where the flat-field value "
            "is 0 or less or not finite") in printed
    assert (f"{expected['clipped_pixels']} clipped at 65535 in {expected['clipped_frames']} frame\n"
            in printed)
    stored = tifffile.imread(str(out / "series_a_edited_tif.tif"))
    assert stored.dtype == np.uint16 and stored.shape[0] == len(frames)

    # Settings-wide conditions stop before processing with exit code 2.
    blurred = tmp_path / "blurred.json"
    blurred.write_text(_pipeline(bg_path, GaussianBlurStep()).to_json(), encoding="utf-8")
    caplog.clear()
    out_blurred = tmp_path / "out_blurred"
    assert batch_cli.main(["--preset", str(blurred), "--inputs", str(series),
                           "--output-dir", str(out_blurred), "--no-avi"]) == 2
    assert "cannot be used together with the enabled Gaussian blur step" in caplog.text
    assert "flat-field correction (I/I0)" in caplog.text
    assert not out_blurred.exists()

    large = _write_background(tmp_path / "large.tif", np.full((12, 16), 20000.0))
    large_preset = tmp_path / "large.json"
    large_preset.write_text(_pipeline(large).to_json(), encoding="utf-8")
    caplog.clear()
    assert batch_cli.main(["--preset", str(large_preset), "--inputs", str(series),
                           "--output-dir", str(tmp_path / "out_large"), "--no-avi"]) == 2
    assert "16220" in caplog.text and "flat-field image" in caplog.text

    # A series of another pixel type fails with English guidance.
    float_series = _write_folder(tmp_path / "series_float", [f.astype(np.float32) for f in frames])
    capsys.readouterr()
    assert batch_cli.main(["--preset", str(preset), "--inputs", str(float_series),
                           "--output-dir", str(tmp_path / "out_float"), "--no-avi"]) == 1
    printed = capsys.readouterr().out
    assert "grayscale integer input images" in printed


def test_cli_stops_when_the_background_needs_an_unavailable_decoder(tmp_path, monkeypatch, caplog):
    """A background that needs a missing imagecodecs decoder stops before processing."""
    from src.preprocess.steps import i0_correction

    batch_cli = _import_cli()
    monkeypatch.setattr(batch_cli.signal, "signal", lambda *_args: None)
    bg_path, source, _frames, _background, _expected = _counting_case(tmp_path)
    preset = tmp_path / "preset.json"
    preset.write_text(_pipeline(bg_path).to_json(), encoding="utf-8")

    def unavailable(path, data=None):
        raise ImageDecoderUnavailableError(f"The imagecodecs decoder is unavailable for {Path(path).name}")

    monkeypatch.setattr(i0_correction, "_imread_unchanged", unavailable)
    out = tmp_path / "out"
    caplog.clear()
    assert batch_cli.main(["--preset", str(preset), "--inputs", str(source),
                           "--output-dir", str(out), "--no-avi"]) == 2
    assert "Cannot read the flat-field image" in caplog.text
    assert "imagecodecs" in caplog.text
    assert not out.exists()


def test_imaging_cache_manifest_uint16(tmp_path):
    bg_path, source, frames, background, expected = _counting_case(tmp_path)
    pipeline_json = _pipeline(bg_path, BCAdjustStep()).to_json()

    first = imaging.run_imaging(source, pipeline_json)
    assert first.ok and not first.from_cache, first.message
    manifest = imaging.read_manifest(first.out_dir)
    assert manifest["output_dtype"] == "uint16"
    assert manifest["value_scale"] == expected["scale"]
    assert manifest["background_max"] == pytest.approx(
        float(np.max(background, where=np.isfinite(background), initial=-np.inf)))
    for key in ("background_invalid_pixels", "clipped_pixels", "clipped_frames"):
        assert manifest[key] == expected[key]
    assert first.integer_output == imaging.integer_output_from_manifest(manifest)
    assert first.integer_output["clipped_pixels"] == expected["clipped_pixels"]
    for path in sorted(first.out_dir.glob("*.tif")):
        assert tifffile.imread(str(path)).dtype == np.uint16

    second = imaging.run_imaging(source, pipeline_json)
    assert second.ok and second.from_cache
    assert second.integer_output == first.integer_output

    # An older version that ignored the option writes float32 under the same
    # settings hash and without output_dtype; such a cache is rebuilt.
    manifest_path = first.out_dir / imaging.MANIFEST_NAME
    for change in ("missing", "float32"):
        edited = dict(imaging.read_manifest(first.out_dir))
        for key in ("output_dtype", "value_scale", "background_max",
                    "background_invalid_pixels", "clipped_pixels", "clipped_frames"):
            edited.pop(key, None)
        if change == "float32":
            edited["output_dtype"] = "float32"
        manifest_path.write_text(json.dumps(edited), encoding="utf-8")
        assert not imaging.is_cache_valid(source, pipeline_json, first.out_dir)
        rebuilt = imaging.run_imaging(source, pipeline_json)
        assert rebuilt.ok and not rebuilt.from_cache, (change, rebuilt.message)
        assert rebuilt.integer_output == first.integer_output

    # Option off: float32, and an existing cache without output_dtype is still reused.
    off_json = _pipeline(bg_path, BCAdjustStep(), save=False).to_json()
    off = imaging.run_imaging(source, off_json)
    assert off.ok and off.integer_output is None
    off_manifest = imaging.read_manifest(off.out_dir)
    assert off_manifest["output_dtype"] == "float32"
    del off_manifest["output_dtype"]
    (off.out_dir / imaging.MANIFEST_NAME).write_text(json.dumps(off_manifest), encoding="utf-8")
    again = imaging.run_imaging(source, off_json)
    assert again.ok and again.from_cache and again.integer_output is None


def test_run_batch_and_run_imaging_write_the_same_pixels(tmp_path):
    bg_path, source, frames, _background, _expected = _counting_case(tmp_path)
    pipeline = _pipeline(bg_path, BCAdjustStep())
    result = _run_one(pipeline, source, output_tiff_folder=tmp_path / "batch_out")
    assert result.status == "ok", result.message
    cached = imaging.run_imaging(source, pipeline.to_json())
    assert cached.ok, cached.message
    batch_files = sorted((tmp_path / "batch_out").glob("Img*.tif"))
    cache_files = sorted(Path(cached.out_dir).glob("Img*.tif"))
    assert len(batch_files) == len(cache_files) == len(frames)
    for batch_file, cache_file in zip(batch_files, cache_files):
        with tifffile.TiffFile(str(batch_file)) as one, tifffile.TiffFile(str(cache_file)) as two:
            np.testing.assert_array_equal(one.pages[0].asarray(), two.pages[0].asarray())
            assert json.loads(one.pages[0].description) == json.loads(two.pages[0].description)


# ============================================================
# Analysis of the stored integers
# ============================================================

def _analysis_case(tmp_path: Path, noise: float = 6.0):
    """Speckle translated by known shifts, seen through a smooth background.

    Raw = rint(transmission * background + read noise) in 10-bit counts. The
    read noise (6 counts) is that of a camera image. Without noise the error
    of this synthetic analysis is only about 0.003 px, so the extra rounding
    of the stored integers (at most 0.5 * B / S counts) shows as 0.1-1.8 %
    over all frames and up to 3 % in one frame, below 1e-4 px.
    """
    from tests.native_input_support import make_blobs, render_translation

    rng = np.random.default_rng(23)
    height = width = 160
    yy, xx = np.mgrid[0:height, 0:width]
    background = (760.0 + 180.0 * np.cos(xx / 37.0) * np.sin(yy / 53.0 + 0.4)).astype(np.float32)
    blobs = make_blobs(rng, width, height, density_px2=14.0, sigma=1.6)
    shifts = [(0.0, 0.0), (0.31, -0.17), (1.43, 0.62), (2.77, -1.38)]
    raw = []
    for dx, dy in shifts:
        pattern = render_translation(blobs, width, height, dx, dy)
        transmission = 0.22 + 0.7 * np.clip(pattern / 1.6, 0.0, 1.0)
        noisy = transmission * background + rng.normal(0.0, noise, size=(height, width))
        raw.append(np.clip(np.rint(noisy), 0, 1023).astype(np.uint16))
    bg_path = _write_background(tmp_path / "bg.tif", background)
    source = _write_folder(tmp_path / "raw", raw)
    return bg_path, source, shifts, (16, 16, width - 32, height - 32)


@pytest.mark.parametrize("noise", [0.0, 6.0], ids=["noiseless", "read_noise_6"])
def test_analysis_same_result_uint16_vs_float32(tmp_path, noise):
    """Known shifts analysed from the float32 and the 16-bit integer outputs.

    Noiseless images show the rounding of the stored integers alone: the
    true-error RMS may grow by at most 2e-4 px, over all frames and in each
    frame. With camera read noise the RMS may differ by at most 1 %. In both
    cases the displacements differ by at most 0.005 px with as many valid points.
    """
    from tests.native_input_support import run_engine

    bg_path, source, shifts, roi = _analysis_case(tmp_path, noise=noise)
    fields = {}
    for save in (False, True):
        out = tmp_path / ("u16" if save else "f32")
        result = _run_one(_pipeline(bg_path, save=save), source, output_tiff_folder=out)
        assert result.status == "ok", result.message
        loader = ImageLoader(str(out))
        try:
            assert loader.source_dtype_name() == ("uint16" if save else "float32")
            frames = [loader.get_analysis_frame(i, mode=ANALYSIS_INPUT_NATIVE) for i in range(len(shifts))]
        finally:
            loader.close()
        fields[save] = run_engine(frames[0], frames[1:], roi, native=True,
                                  subpixel_method="icgn", search_range=6, step_size=4)
    errors = {False: [], True: []}
    for index, (dx, dy) in enumerate(shifts[1:]):
        u_f, v_f, _ = fields[False][index]
        u_u, v_u, _ = fields[True][index]
        valid_f = np.isfinite(u_f) & np.isfinite(v_f)
        valid_u = np.isfinite(u_u) & np.isfinite(v_u)
        assert int(valid_f.sum()) == int(valid_u.sum()) > 0
        both = valid_f & valid_u
        difference = max(float(np.max(np.abs(u_f[both] - u_u[both]))),
                         float(np.max(np.abs(v_f[both] - v_u[both]))))
        assert difference <= 0.005
        errors[False].append(np.hypot(u_f[valid_f] - dx, v_f[valid_f] - dy))
        errors[True].append(np.hypot(u_u[valid_u] - dx, v_u[valid_u] - dy))
    rms = {save: float(np.sqrt(np.mean(np.concatenate(errors[save]) ** 2))) for save in errors}
    if noise == 0.0:
        assert rms[True] - rms[False] <= 2e-4, rms
        for index, (error_f, error_u) in enumerate(zip(errors[False], errors[True])):
            per_frame = float(np.sqrt(np.mean(error_u ** 2))) - float(np.sqrt(np.mean(error_f ** 2)))
            assert per_frame <= 2e-4, (index, per_frame)
    else:
        assert abs(rms[True] - rms[False]) <= 0.01 * rms[False], rms


def test_legacy_uint8_path_uint16(tmp_path):
    bg_path, source, shifts, _roi = _analysis_case(tmp_path)
    loaders = {}
    results = {}
    for save in (False, True):
        out = tmp_path / ("u16" if save else "f32")
        results[save] = _run_one(_pipeline(bg_path, BCAdjustStep(), save=save), source,
                                 output_tiff_folder=out)
        assert results[save].status == "ok", results[save].message
        loaders[save] = ImageLoader(str(out))
    try:
        lower, upper = float(results[False].bc_min), float(results[False].bc_max)
        scale = results[True].value_scale
        assert loaders[False].ensure_display_range() == pytest.approx((lower, upper))
        assert loaders[True].ensure_display_range() == pytest.approx((lower * scale, upper * scale))
        tolerance = 1 + math.ceil(255.0 / ((upper - lower) * scale))
        for index in range(len(shifts)):
            first = loaders[False].get_analysis_frame(index, mode=ANALYSIS_INPUT_LEGACY_UINT8)
            second = loaders[True].get_analysis_frame(index, mode=ANALYSIS_INPUT_LEGACY_UINT8)
            assert first.dtype == second.dtype == np.uint8
            assert int(np.max(np.abs(first.astype(np.int32) - second.astype(np.int32)))) <= tolerance
    finally:
        for loader in loaders.values():
            loader.close()


# ============================================================
# Failure messages
# ============================================================

def test_user_errors_uint16():
    assert set(_ERR.REASONS) == {
        user_errors.INTEGER_OUTPUT_OTHER_STEP,
        user_errors.INTEGER_OUTPUT_MULTIPLE_I0,
        user_errors.INTEGER_OUTPUT_INPUT_TYPE,
        user_errors.INTEGER_OUTPUT_BACKGROUND_TOO_LARGE,
        user_errors.INTEGER_OUTPUT_BACKGROUND_NO_POSITIVE,
    }
    cases = [
        _ERR("raw English detail", reason=_ERR.REASON_OTHER_STEP, step_name="temporal_average"),
        _ERR("raw English detail", reason=_ERR.REASON_MULTIPLE_I0),
        _ERR("raw English detail", reason=_ERR.REASON_INPUT_TYPE, frame_index=4),
        _ERR("raw English detail", reason=_ERR.REASON_BACKGROUND_TOO_LARGE, background_max=20000.0),
        _ERR("raw English detail", reason=_ERR.REASON_BACKGROUND_NO_POSITIVE),
    ]
    generic = {
        user_errors.user_error_message(RuntimeError(), context=context)
        for context in (user_errors.GENERAL, user_errors.EXPORT, user_errors.ANALYSIS)
    }
    messages = []
    for error in cases:
        message = user_errors.user_error_message(error, context=user_errors.EXPORT)
        assert message == user_errors.user_error_message(error, context=user_errors.ANALYSIS)
        assert message not in generic
        assert message.count("\n") == 1
        assert "raw English detail" not in message
        assert _CJK.search(message)
        messages.append(message)
        restored = pickle.loads(pickle.dumps(error))
        assert (restored.reason, restored.step_name, restored.background_max) == (
            error.reason, error.step_name, error.background_max)
        try:
            raise RuntimeError("wrapper") from error
        except RuntimeError as wrapped:
            assert user_errors.user_error_message(wrapped) == message
    assert len(set(messages)) == 5
    assert "［時間方向平均］" in messages[0]
    assert "20000" in messages[3]

    previous = i18n.get_language()
    try:
        for language in ("en", "fr"):
            i18n.set_language(language)
            for error in cases:
                message = user_errors.user_error_message(error)
                assert message.count("\n") == 1, language
                assert not _CJK.search(message), (language, message)
                assert "raw English detail" not in message
    finally:
        i18n.set_language(previous)


# ============================================================
# Writing without imagecodecs
# ============================================================

def test_uint16_writers_need_no_imagecodecs(tmp_path):
    script = tmp_path / "no_codecs.py"
    script.write_text(textwrap.dedent("""
        import sys
        sys.modules["imagecodecs"] = None  # import imagecodecs now fails
        sys.path.insert(0, sys.argv[1])
        from pathlib import Path
        import numpy as np
        import tifffile
        from src.preprocess.exporters import TiffFolderWriter, TiffStackWriter
        from src.preprocess.integer_output import IntegerOutputPlan

        assert getattr(tifffile, "imagecodecs", None) is None
        out = Path(sys.argv[2])
        plan = IntegerOutputPlan(scale=1024, background_max=900.0,
                                 invalid_mask=np.zeros((6, 8), bool),
                                 background_invalid_pixels=0, background_sha256="0" * 64)
        ratio = np.arange(48, dtype=np.float32).reshape(6, 8) / 50.0
        with TiffStackWriter(out / "s.tif") as writer:
            writer.set_integer_output(plan)
            writer.write_frame(0, ratio)
            writer.write_frame(1, ratio)
        with TiffFolderWriter(out / "f") as writer:
            writer.set_integer_output(plan)
            writer.write_frame(0, ratio)
        expected = np.rint(ratio * 1024).astype(np.uint16)
        stack = tifffile.imread(str(out / "s.tif"))
        assert stack.shape == (2, 6, 8) and (stack[1] == expected).all()
        assert (tifffile.imread(str(out / "f" / "Img000000.tif")) == expected).all()
        with tifffile.TiffFile(str(out / "f" / "Img000000.tif")) as tif:
            assert int(tif.pages[0].compression) == 8 and int(tif.pages[0].predictor) == 1
        print("written without imagecodecs")
    """), encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "-X", "utf8", str(script), str(_ROOT), str(tmp_path)],
        capture_output=True, text=True, timeout=180,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert "written without imagecodecs" in process.stdout
