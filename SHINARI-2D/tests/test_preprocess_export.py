"""Check preprocessing exports with a small synthetic image stack.

TIFF checks cover pixel values, data types, naming, and display-range metadata.
The AVI checks cover file creation, opening, frame count, image dimensions, and
releasing the video writer when writing fails.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))



from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile

from src.preprocess.exporters import (
    AviStackWriter,
    TiffFolderWriter,
    TiffStackWriter,
)
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.steps import (
    BCAdjustStep,
    I0CorrectionStep,
    OutlierRemovalStep,
)


def _setup_pipeline(tmp_path: Path) -> tuple[ProcessingPipeline, np.ndarray]:
    bg = np.full((20, 20), 2.0, dtype=np.float32)
    bg_path = tmp_path / "bg.tif"
    tifffile.imwrite(str(bg_path), bg)

    stack = np.full((4, 20, 20), 4.0, dtype=np.float32)
    stack[1, 5, 5] = 50.0  # hot pixel

    pipeline = ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
            OutlierRemovalStep(radius=1, threshold=0.5, which="Bright"),
            BCAdjustStep(roi_x=2, roi_y=2, roi_width=10, roi_height=10, ref_slice=1),
        ]
    )
    return pipeline, stack


def test_export_tiff_roundtrip(tmp_path: Path) -> None:
    pipeline, stack = _setup_pipeline(tmp_path)
    ctx: dict = {"ref_slice": 1}
    processed = pipeline.apply(stack, ctx=ctx)
    out_path = tmp_path / "out.tif"
    with TiffStackWriter(out_path) as w:
        for i in range(processed.shape[0]):
            w.write_frame(i, processed[i])

    # Read back: confirm it is still 32-bit float
    arr = tifffile.imread(str(out_path))
    assert arr.dtype == np.float32
    assert arr.shape == stack.shape
    np.testing.assert_allclose(arr, processed)


def test_export_tiff_folder_roundtrip(tmp_path: Path) -> None:
    """Check sequential TIFF filenames and float32 pixel values."""
    pipeline, stack = _setup_pipeline(tmp_path)
    ctx: dict = {"ref_slice": 1}
    processed = pipeline.apply(stack, ctx=ctx)
    out_dir = tmp_path / "out_folder"
    with TiffFolderWriter(out_dir) as w:
        for i in range(processed.shape[0]):
            w.write_frame(i, processed[i])
    # Files were created
    files = sorted(out_dir.glob("Img*.tif"))
    assert len(files) == processed.shape[0]
    # Names are sequentially numbered
    assert files[0].name == "Img000000.tif"
    assert files[-1].name == f"Img{processed.shape[0]-1:06d}.tif"
    # Contents match as 32-bit float
    for i, f in enumerate(files):
        read = tifffile.imread(str(f))
        assert read.dtype == np.float32
        assert read.shape == processed.shape[1:]
        np.testing.assert_allclose(read, processed[i])


def test_tiff_folder_embeds_display_range(tmp_path: Path) -> None:
    """Check that each TIFF stores display intensity limits in ImageDescription."""
    import json
    out_dir = tmp_path / "rng"
    w = TiffFolderWriter(out_dir)
    w.set_display_range(0.2, 0.4)
    frame = np.full((8, 8), 0.3, dtype=np.float32)
    for i in range(3):
        w.write_frame(i, frame)
    w.close()
    # Embedded in every file (so it can be read even when the analysis start frame is not the first one)
    files = sorted(out_dir.glob("Img*.tif"))
    assert len(files) == 3
    for f in files:
        with tifffile.TiffFile(str(f)) as tf:
            d = json.loads(tf.pages[0].description)
        assert abs(d["shinari_display_min"] - 0.2) < 1e-6
        assert abs(d["shinari_display_max"] - 0.4) < 1e-6
        # Pixel data retains its float32 data type.
        assert tifffile.imread(str(f)).dtype == np.float32


def test_tiff_stack_embeds_display_range(tmp_path: Path) -> None:
    """Check display intensity limits in the first page of a multi-page TIFF."""
    import json
    out = tmp_path / "rng.tif"
    with TiffStackWriter(out) as w:
        w.set_display_range(1.0, 5.0)
        for i in range(3):
            w.write_frame(i, np.full((8, 8), 2.0, dtype=np.float32))
    with tifffile.TiffFile(str(out)) as tf:
        assert len(tf.pages) == 3
        d = json.loads(tf.pages[0].description)
    assert abs(d["shinari_display_min"] - 1.0) < 1e-6
    assert abs(d["shinari_display_max"] - 5.0) < 1e-6


def test_tiff_writer_without_display_minimum_metadata(tmp_path: Path) -> None:
    """Check that output without set_display_range omits display-minimum metadata."""
    out_dir = tmp_path / "norng"
    with TiffFolderWriter(out_dir) as w:
        w.write_frame(0, np.full((8, 8), 0.3, dtype=np.float32))
    f = sorted(out_dir.glob("Img*.tif"))[0]
    with tifffile.TiffFile(str(f)) as tf:
        desc = tf.pages[0].description
    # An empty description or one without display-minimum metadata is accepted.
    assert not desc or "shinari_display_min" not in desc


def test_export_tiff_folder_custom_naming(tmp_path: Path) -> None:
    """Custom prefix / digits / suffix specification."""
    out_dir = tmp_path / "custom"
    frame = np.ones((4, 4), dtype=np.float32)
    with TiffFolderWriter(out_dir, prefix="frame_", digits=4, suffix=".tiff") as w:
        w.write_frame(0, frame)
        w.write_frame(1, frame * 2)
    files = sorted(out_dir.glob("frame_*.tiff"))
    assert [f.name for f in files] == ["frame_0000.tiff", "frame_0001.tiff"]


@pytest.mark.codec
def test_export_avi_runs(tmp_path: Path) -> None:
    pipeline, stack = _setup_pipeline(tmp_path)
    ctx: dict = {"ref_slice": 1}
    processed = pipeline.apply(stack, ctx=ctx)

    out_path = tmp_path / "out.avi"
    with AviStackWriter(
        out_path, fps=30.0, bc_min=ctx["bc_min"], bc_max=ctx["bc_max"],
    ) as w:
        for i in range(processed.shape[0]):
            w.write_frame(i, processed[i])
    assert out_path.exists()
    assert out_path.stat().st_size > 0

    # Read back: confirm frame count and image size
    cap = cv2.VideoCapture(str(out_path))
    assert cap.isOpened()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    assert n == stack.shape[0]
    assert (h, w) == stack.shape[1:]


def test_avi_stack_writer_releases_writer_when_writing_raises(
    tmp_path: Path, monkeypatch,
) -> None:
    """An exception while writing must still release every VideoWriter it opened."""
    import pytest

    from src.preprocess import exporters

    real_writer = cv2.VideoWriter
    created: list = []

    class _CountingWriter:
        def __init__(self, *args, **kwargs) -> None:
            self._inner = real_writer(*args, **kwargs)
            self.released = 0
            created.append(self)

        def isOpened(self) -> bool:
            return self._inner.isOpened()

        def write(self, frame) -> None:
            self._inner.write(frame)

        def release(self) -> None:
            self.released += 1
            self._inner.release()

    monkeypatch.setattr(exporters.cv2, "VideoWriter", _CountingWriter)

    stack = np.full((5, 8, 8), 100, dtype=np.uint8)
    with pytest.raises(RuntimeError, match="writing failed"):
        with AviStackWriter(
            tmp_path / "write_error.avi", fps=30.0, bc_min=0.0, bc_max=255.0,
        ) as w:
            for i in range(stack.shape[0]):
                w.write_frame(i, stack[i])
                if i == 1:
                    raise RuntimeError("writing failed")

    assert created
    assert all(writer.released == 1 for writer in created)
