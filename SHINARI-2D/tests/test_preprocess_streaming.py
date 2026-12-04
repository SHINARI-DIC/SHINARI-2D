"""Tests for the streaming export path.

- Selected pipelines compare whole-stack and streaming outputs within
  the specified numerical tolerances.
- Cancellation interrupts frame processing and measurement sampling.
- Results written by ``TiffStackWriter`` / ``AviStackWriter`` can be read back.
- ``ImageStack`` works with a lazy folder provider.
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

from src.preprocess.exporters import AviStackWriter, TiffStackWriter
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.stack_io import ImageStack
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


# ============================================================
# Utilities for building test stacks
# ============================================================

def _make_pipeline(bg_path: Path) -> ProcessingPipeline:
    return ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
            OutlierRemovalStep(radius=1, threshold=1.0, which="Bright"),
            BCAdjustStep(roi_x=0, roi_y=0, roi_width=4, roi_height=4, ref_slice=2),
        ]
    )


def _write_test_inputs(tmp_path: Path) -> tuple[Path, np.ndarray, Path]:
    bg = np.full((6, 6), 2.0, dtype=np.float32)
    bg_path = tmp_path / "bg.tif"
    tifffile.imwrite(str(bg_path), bg)

    rng = np.random.default_rng(seed=42)
    stack = rng.uniform(1.0, 10.0, size=(5, 6, 6)).astype(np.float32)
    stack_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(stack_path), stack)
    return bg_path, stack, stack_path


# ============================================================
# Numerical equivalence: eager vs streaming
# ============================================================

def test_streaming_matches_eager(tmp_path: Path) -> None:
    bg_path, stack, stack_path = _write_test_inputs(tmp_path)
    pipeline = _make_pipeline(bg_path)

    # eager: full-stack computation via pipeline.apply()
    eager = pipeline.apply(stack, ctx={"ref_slice": 2})
    # Get bc_min/max from the eager path
    eager_ctx: dict = {"ref_slice": 2}
    pipeline.apply(stack, ctx=eager_ctx)

    # streaming: ImageStack + apply_streaming
    img = ImageStack.from_path(stack_path)
    received: dict[int, np.ndarray] = {}

    streamed_ctx = pipeline.apply_streaming(
        img,
        {"ref_slice": 2},
        on_frame=lambda i, out, c: received.setdefault(i, out.copy()),
    )

    streamed = np.stack([received[i] for i in range(stack.shape[0])])
    np.testing.assert_allclose(streamed, eager, atol=1e-5)
    assert streamed_ctx["bc_min"] == pytest.approx(eager_ctx["bc_min"])
    assert streamed_ctx["bc_max"] == pytest.approx(eager_ctx["bc_max"])


# ============================================================
# Cancel
# ============================================================

def test_streaming_cancel_stops_loop(tmp_path: Path) -> None:
    bg_path, _, stack_path = _write_test_inputs(tmp_path)
    pipeline = _make_pipeline(bg_path)
    img = ImageStack.from_path(stack_path)

    received: list[int] = []
    cancelled = False

    def receive_frame(index, _out, _ctx):
        nonlocal cancelled
        received.append(index)
        cancelled = True

    def cancel_after_first_frame() -> bool:
        return cancelled

    ctx = pipeline.apply_streaming(
        img,
        {"ref_slice": 2},
        on_frame=receive_frame,
        cancel=cancel_after_first_frame,
    )

    assert ctx.get("_cancelled") is True
    assert len(received) < img.n_frames  # stopped before all frames were written
    assert len(received) >= 1  # at least one frame was written


# ============================================================
# Streaming writer round-trip
# ============================================================

def test_tiff_stack_writer_streaming(tmp_path: Path) -> None:
    bg_path, _, stack_path = _write_test_inputs(tmp_path)
    pipeline = _make_pipeline(bg_path)
    img = ImageStack.from_path(stack_path)

    out_path = tmp_path / "out_streamed.tif"
    with TiffStackWriter(out_path) as w:
        pipeline.apply_streaming(
            img, {"ref_slice": 2},
            on_frame=lambda i, frame, c: w.write_frame(i, frame),
        )

    arr = tifffile.imread(str(out_path))
    assert arr.shape == img.shape
    assert arr.dtype == np.float32

    # Matches the eager result from the same pipeline
    eager = pipeline.apply(img.to_array(), ctx={"ref_slice": 2})
    np.testing.assert_allclose(arr, eager, atol=1e-5)


def test_avi_stack_writer_streaming(tmp_path: Path) -> None:
    bg_path, _, stack_path = _write_test_inputs(tmp_path)
    pipeline = _make_pipeline(bg_path)
    img = ImageStack.from_path(stack_path)

    # Run BC measurement ahead of time
    ctx = pipeline.measure_bc(img, {"ref_slice": 2})
    assert "bc_min" in ctx and "bc_max" in ctx

    out_path = tmp_path / "out_streamed.avi"
    with AviStackWriter(
        out_path, fps=30.0, bc_min=ctx["bc_min"], bc_max=ctx["bc_max"]
    ) as w:
        pipeline.apply_streaming(
            img, ctx,
            on_frame=lambda i, frame, c: w.write_frame(i, frame),
        )

    assert out_path.exists() and out_path.stat().st_size > 0
    cap = cv2.VideoCapture(str(out_path))
    assert cap.isOpened()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert n == img.n_frames


def test_avi_stack_writer_rejects_frames_after_close(tmp_path: Path) -> None:
    """Writing after close must not reopen the path and replace the finished video."""
    out_path = tmp_path / "closed.avi"
    frame = np.full((16, 24), 100.0, dtype=np.float32)
    writer = AviStackWriter(out_path, fps=30.0, bc_min=0.0, bc_max=255.0)
    for i in range(4):
        writer.write_frame(i, frame)
    writer.close()
    writer.close()  # a second close stays harmless

    with pytest.raises(RuntimeError, match="closed"):
        writer.write_frame(4, frame)
    writer.close()

    cap = cv2.VideoCapture(str(out_path))
    assert cap.isOpened()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert n == 4


# ============================================================
# Lazy video and folder providers
# ============================================================

def test_lazy_video_provider(tmp_path: Path) -> None:
    """AVI input also goes through the lazy loader instead of pre-loading all frames."""
    out_path = tmp_path / "test.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    n, h, w = 5, 16, 24
    writer = cv2.VideoWriter(str(out_path), fourcc, 30.0, (w, h), isColor=False)
    is_color = False
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(out_path), fourcc, 30.0, (w, h), isColor=True)
        is_color = True
    assert writer.isOpened(), "Cannot open VideoWriter for test"
    for i in range(n):
        frame = np.full((h, w), (i + 1) * 30, dtype=np.uint8)
        if is_color:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        writer.write(frame)
    writer.release()

    stack = ImageStack.from_path(out_path)
    assert stack.lazy is True
    # Backed by a lazy provider, not an in-memory ndarray
    assert not isinstance(stack.data, np.ndarray)
    assert stack.shape == (n, h, w)
    assert stack.n_frames == n

    # Sequential reads retrieve all frames
    frames = list(stack.iter_frames())
    assert len(frames) == n
    for f in frames:
        assert f.dtype == np.float32
        assert f.shape == (h, w)
    # Values differ between frames (approximate comparison because of lossy compression)
    assert not np.allclose(frames[0], frames[-1], atol=10.0)

    # Also readable via random access (seek path)
    f2 = stack.get_frame(2)
    assert f2.shape == (h, w)


def test_lazy_folder_provider(tmp_path: Path) -> None:
    folder = tmp_path / "frames"
    folder.mkdir()
    rng = np.random.default_rng(seed=7)
    n = 4
    h, w = 8, 12
    for i in range(n):
        img = rng.uniform(0, 100, size=(h, w)).astype(np.float32)
        tifffile.imwrite(str(folder / f"img{i:04d}.tif"), img)

    stack = ImageStack.from_path(folder)
    assert stack.lazy is True
    assert stack.shape == (n, h, w)
    assert stack.n_frames == n

    # Does not hold the whole ndarray at once (self.data is not an ndarray)
    assert not isinstance(stack.data, np.ndarray)

    # Arbitrary frames can be read correctly
    f0 = stack.get_frame(0)
    f3 = stack.get_frame(3)
    assert f0.dtype == np.float32
    assert f0.shape == (h, w)
    assert f3.shape == (h, w)
    # Different frames have different content (randomly generated)
    assert not np.allclose(f0, f3)

    # iter_frames retrieves all frames
    frames = list(stack.iter_frames())
    assert len(frames) == n


def test_folder_colour_tiff_has_the_same_gray_value_as_png(tmp_path: Path) -> None:
    """tifffile returns RGB; the folder reader must give the same gray as OpenCV's BGR."""
    folder = tmp_path / "colour"
    folder.mkdir()
    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 200, 50, 10  # R, G, B
    tifffile.imwrite(str(folder / "a_rgb.tif"), rgb, photometric="rgb")
    assert cv2.imwrite(str(folder / "b_png.png"), rgb[..., ::-1])  # OpenCV writes BGR
    rgba = np.concatenate([rgb, np.full((6, 8, 1), 255, np.uint8)], axis=2)
    tifffile.imwrite(
        str(folder / "c_rgba.tif"), rgba, photometric="rgb", extrasamples=["unassalpha"],
    )
    gray_2d = np.full((6, 8), 31, dtype=np.uint8)
    tifffile.imwrite(str(folder / "d_gray.tif"), gray_2d)

    stack = ImageStack.from_path(folder)
    assert stack.shape == (4, 6, 8)
    expected = 0.299 * 200 + 0.587 * 50 + 0.114 * 10
    for index in range(3):
        assert abs(float(stack.get_frame(index).mean()) - expected) < 1.0, index
    assert float(stack.get_frame(3).mean()) == 31.0


def _write_single_file_colour_tiffs(folder: Path) -> dict[str, Path]:
    """Single-file TIFFs with two or more samples per pixel."""
    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 200, 50, 10  # R, G, B
    alpha = np.full((6, 8, 1), 255, dtype=np.uint8)
    paths = {
        "rgb": folder / "rgb.tif",
        "rgba": folder / "rgba.tif",
        "planar_rgb": folder / "planar_rgb.tif",
        "gray_alpha": folder / "gray_alpha.tif",
        "multipage_rgb": folder / "multipage_rgb.tif",
    }
    tifffile.imwrite(str(paths["rgb"]), rgb, photometric="rgb")
    tifffile.imwrite(
        str(paths["rgba"]), np.concatenate([rgb, alpha], axis=2),
        photometric="rgb", extrasamples=["unassalpha"],
    )
    tifffile.imwrite(
        str(paths["planar_rgb"]), np.moveaxis(rgb, -1, 0),
        photometric="rgb", planarconfig="separate",
    )
    tifffile.imwrite(
        str(paths["gray_alpha"]), np.concatenate([alpha // 8, alpha], axis=2),
        photometric="minisblack", extrasamples=["unassalpha"],
    )
    tifffile.imwrite(str(paths["multipage_rgb"]), np.stack([rgb] * 3), photometric="rgb")
    return paths


@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize(
    "name", ["rgb", "rgba", "planar_rgb", "gray_alpha", "multipage_rgb"]
)
def test_single_file_colour_tiff_is_rejected_instead_of_misread(
    tmp_path: Path, name: str, lazy: bool,
) -> None:
    """A colour TIFF must be rejected, not loaded as frames of the wrong shape (e.g. 6 frames x 3 columns)."""
    path = _write_single_file_colour_tiffs(tmp_path)[name]
    with pytest.raises(ValueError, match="Colour TIFF is not supported as a single file") as caught:
        ImageStack.from_path(path, lazy=lazy)
    assert path.name in str(caught.value)
    assert "samples per pixel" in str(caught.value)


@pytest.mark.parametrize("lazy", [True, False])
def test_single_file_gray_tiff_still_loads(tmp_path: Path, lazy: bool) -> None:
    one_page = tmp_path / "one.tif"
    tifffile.imwrite(str(one_page), np.full((6, 8), 31, dtype=np.uint8))
    stack = ImageStack.from_path(one_page, lazy=lazy)
    assert stack.shape == (1, 6, 8)
    assert float(stack.get_frame(0).mean()) == 31.0

    # Three pages must stay three gray pages, not be taken for the three colours of one image.
    for n_pages in (3, 5):
        many = tmp_path / f"many{n_pages}.tif"
        pages = np.stack(
            [np.full((6, 8), 10 * (i + 1), dtype=np.uint8) for i in range(n_pages)]
        )
        tifffile.imwrite(str(many), pages, photometric="minisblack")
        stack = ImageStack.from_path(many, lazy=lazy)
        assert stack.shape == (n_pages, 6, 8)
        assert stack.lazy is lazy
        assert isinstance(stack.data, np.memmap) is lazy
        assert [float(stack.get_frame(i).mean()) for i in range(n_pages)] == [
            10.0 * (i + 1) for i in range(n_pages)
        ]


@pytest.mark.parametrize("lazy", [True, False])
def test_unreadable_tiff_keeps_the_tifffile_error(tmp_path: Path, lazy: bool) -> None:
    broken = tmp_path / "broken.tif"
    broken.write_bytes(b"not a tiff at all")
    with pytest.raises(tifffile.TiffFileError):
        ImageStack.from_path(broken, lazy=lazy)


# ============================================================
# Streaming consistency for pipelines that include TemporalAverage
# ============================================================

def _make_temporal_pipeline(bg_path: Path) -> ProcessingPipeline:
    return ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
            LogTransformStep(norm=1.0, sign="negative"),
            TemporalAverageStep(n_frames=3, mode="centered"),
            GaussianBlurStep(sigma=0.8),
            BCAdjustStep(roi_x=0, roi_y=0, roi_width=4, roi_height=4, ref_slice=2),
        ]
    )


def test_apply_streaming_with_temporal_matches_eager(tmp_path: Path) -> None:
    """Compare outputs with a three-frame centered temporal average within tolerance."""
    bg_path, stack, stack_path = _write_test_inputs(tmp_path)
    pipeline = _make_temporal_pipeline(bg_path)

    eager = pipeline.apply(stack, ctx={"ref_slice": 2})

    img = ImageStack.from_path(stack_path)
    received: dict[int, np.ndarray] = {}
    streamed_ctx = pipeline.apply_streaming_with_temporal(
        img,
        {"ref_slice": 2},
        on_frame=lambda i, out, c: received.setdefault(i, out.copy()),
    )
    streamed = np.stack([received[i] for i in range(stack.shape[0])])
    np.testing.assert_allclose(streamed, eager, atol=1e-4)
    assert "bc_min" in streamed_ctx and "bc_max" in streamed_ctx


def test_temporal_bc_neighbors_reuse_auto_inpaint_detect_mask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BC neighbors must use the same sparse mask as the main stream.

    A 2D auto-inpaint call without ``fixed_pattern_detect_mask`` falls back to
    replacing the complete rectangular ROI.  Record every 2D invocation of
    the pre-temporal fixed-pattern step so the two BC-neighbor calls cannot
    silently take that fallback path.
    """
    rng = np.random.default_rng(seed=20260801)
    stack = rng.uniform(0.2, 1.0, size=(5, 8, 8)).astype(np.float32)
    stack_path = tmp_path / "auto_inpaint_temporal_bc.tif"
    tifffile.imwrite(str(stack_path), stack)

    fp_step = FixedPatternRemovalStep(
        roi_x=2,
        roi_y=2,
        roi_width=4,
        roi_height=4,
        mode="auto_inpaint",
        n_sample_frames=5,
        threshold_dilate=0,
    )
    detected_mask = np.zeros((8, 8), dtype=bool)
    detected_mask[3, 4] = True
    monkeypatch.setattr(
        fp_step,
        "detect_contam_mask",
        lambda samples, roi_mask: detected_mask,
    )

    original_apply = fp_step.apply
    masks_seen_by_2d_apply: list[object] = []

    def record_apply(frame: np.ndarray, ctx: dict) -> np.ndarray:
        if frame.ndim == 2:
            masks_seen_by_2d_apply.append(ctx.get("fixed_pattern_detect_mask"))
        return original_apply(frame, ctx)

    monkeypatch.setattr(fp_step, "apply", record_apply)
    pipeline = ProcessingPipeline(
        steps=[
            fp_step,
            TemporalAverageStep(n_frames=3, mode="centered"),
            BCAdjustStep(
                roi_x=0,
                roi_y=0,
                roi_width=8,
                roi_height=8,
                ref_slice=2,
            ),
        ]
    )

    img = ImageStack.from_path(stack_path)
    result_ctx = pipeline.apply_streaming_with_temporal(
        img,
        {"ref_slice": 2},
        on_frame=lambda i, out, ctx: None,
    )

    # 2 BC-neighbor frames + 1 BC reference frame + 5 main-stream frames.
    assert len(masks_seen_by_2d_apply) == 8
    assert all(mask is detected_mask for mask in masks_seen_by_2d_apply)
    assert result_ctx["fixed_pattern_detect_mask"] is detected_mask


def test_apply_streaming_with_temporal_no_temporal_falls_back(tmp_path: Path) -> None:
    """A pipeline without TemporalAverage delegates to apply_streaming."""
    bg_path, _, stack_path = _write_test_inputs(tmp_path)
    pipeline = _make_pipeline(bg_path)  # no temporal step
    img = ImageStack.from_path(stack_path)

    received: dict[int, np.ndarray] = {}
    ctx = pipeline.apply_streaming_with_temporal(
        img, {"ref_slice": 2},
        on_frame=lambda i, out, c: received.setdefault(i, out.copy()),
    )
    assert len(received) == img.n_frames
    # Just confirm the result matches the delegated apply_streaming
    received2: dict[int, np.ndarray] = {}
    pipeline.apply_streaming(
        img, {"ref_slice": 2},
        on_frame=lambda i, out, c: received2.setdefault(i, out.copy()),
    )
    for i in range(img.n_frames):
        np.testing.assert_allclose(received[i], received2[i], atol=1e-6)


def test_apply_streaming_with_temporal_cancel(tmp_path: Path) -> None:
    """Temporal-aware streaming can also be stopped midway via cancel."""
    bg_path, _, stack_path = _write_test_inputs(tmp_path)
    pipeline = _make_temporal_pipeline(bg_path)
    img = ImageStack.from_path(stack_path)

    received: list[int] = []
    counter = {"n": 0}

    def cancel_after_some() -> bool:
        counter["n"] += 1
        return counter["n"] > 6  # cancel a few frames after emit, following measure_bc

    ctx = pipeline.apply_streaming_with_temporal(
        img, {"ref_slice": 2},
        on_frame=lambda i, out, c: received.append(i),
        cancel=cancel_after_some,
    )
    assert ctx.get("_cancelled") is True
    assert len(received) < img.n_frames


def test_streaming_fixed_pattern_roi_mean_matches_material(tmp_path: Path) -> None:
    """Compare the corrected ROI mean with the synthetic material mean
    and check an unchanged region outside the ROI."""
    H, W = 24, 24
    T = 20
    # Material: random texture in the time direction
    rng = np.random.default_rng(2026)
    material = 1.0 + rng.normal(0, 0.05, size=(T, H, W)).astype(np.float32)
    # Contamination: -0.4 inside the ROI
    contam = np.zeros((H, W), dtype=np.float32)
    contam[8:14, 10:18] = -0.4
    contaminated = (material + contam[None]).astype(np.float32)

    stack_path = tmp_path / "contaminated.tif"
    tifffile.imwrite(str(stack_path), contaminated)

    pipeline = ProcessingPipeline(
        steps=[
            FixedPatternRemovalStep(
                roi_x=10, roi_y=8, roi_width=8, roi_height=6,
                mode="subtract", n_sample_frames=15,
            ),
        ]
    )
    img = ImageStack.from_path(stack_path)
    received: dict[int, np.ndarray] = {}
    ctx = pipeline.apply_streaming(
        img, {}, on_frame=lambda i, out, c: received.setdefault(i, out.copy())
    )
    streamed = np.stack([received[i] for i in range(T)])
    assert "fixed_pattern_map" in ctx
    # Compare ROI means with an absolute tolerance of 0.1.
    np.testing.assert_allclose(
        np.mean(streamed[:, 8:14, 10:18]),
        np.mean(material[:, 8:14, 10:18]),
        atol=0.1,
    )
    # Check the sampled region outside the ROI.
    np.testing.assert_allclose(
        streamed[:, 0:5, 0:5], contaminated[:, 0:5, 0:5], atol=1e-5
    )


def test_streaming_with_temporal_and_fixed_pattern(tmp_path: Path) -> None:
    """Compare ROI means after fixed-pattern removal and a three-frame average."""
    H, W = 20, 20
    T = 15
    rng = np.random.default_rng(42)
    material = 1.0 + rng.normal(0, 0.1, size=(T, H, W)).astype(np.float32)
    contam = np.zeros((H, W), dtype=np.float32)
    contam[5:10, 7:12] = -0.3
    contaminated = (material + contam[None]).astype(np.float32)
    stack_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(stack_path), contaminated)

    pipeline = ProcessingPipeline(
        steps=[
            FixedPatternRemovalStep(
                roi_x=7, roi_y=5, roi_width=5, roi_height=5,
                mode="subtract", n_sample_frames=10,
            ),
            TemporalAverageStep(n_frames=3, mode="centered"),
        ]
    )
    img = ImageStack.from_path(stack_path)
    received: dict[int, np.ndarray] = {}
    ctx = pipeline.apply_streaming_with_temporal(
        img, {},
        on_frame=lambda i, out, c: received.setdefault(i, out.copy()),
    )
    assert "fixed_pattern_map" in ctx
    streamed = np.stack([received[i] for i in range(T)])
    # Across the ROI at central time indices, output is close to the material value
    roi_center_out = streamed[5:10, 5:10, 7:12]
    roi_center_true = material[5:10, 5:10, 7:12]
    np.testing.assert_allclose(
        float(np.mean(roi_center_out)),
        float(np.mean(roi_center_true)),
        atol=0.15,
    )


def test_apply_streaming_with_temporal_trailing(tmp_path: Path) -> None:
    """Compare trailing three-frame averaging outputs within tolerance."""
    bg_path, stack, stack_path = _write_test_inputs(tmp_path)
    pipeline = ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
            TemporalAverageStep(n_frames=3, mode="trailing"),
        ]
    )

    eager = pipeline.apply(stack, ctx={})
    img = ImageStack.from_path(stack_path)
    received: dict[int, np.ndarray] = {}
    pipeline.apply_streaming_with_temporal(
        img, {},
        on_frame=lambda i, out, c: received.setdefault(i, out.copy()),
    )
    streamed = np.stack([received[i] for i in range(stack.shape[0])])
    np.testing.assert_allclose(streamed, eager, atol=1e-4)


# ============================================================
# CLAHE common range
# ============================================================

def test_streaming_clahe_matches_eager(tmp_path: Path) -> None:
    """Compare CLAHE outputs within tolerance for a five-frame stack.

    All frames fit within RANGE_SAMPLE_FRAMES and are sampled after the
    preceding blur step, providing a shared range for this comparison.
    """
    rng = np.random.default_rng(seed=20260612)
    frames = []
    for t in range(5):
        f = 0.3 + 0.1 * t + 0.05 * rng.standard_normal((24, 24))
        frames.append(f.astype(np.float32))
    stack = np.stack(frames, axis=0)
    stack_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(stack_path), stack)

    pipeline = ProcessingPipeline(
        steps=[
            GaussianBlurStep(sigma=0.8),
            CLAHEStep(clip_limit=2.0, tile_grid=4),
        ]
    )

    eager = pipeline.apply(stack.copy(), ctx={})

    img = ImageStack.from_path(stack_path)
    received: dict[int, np.ndarray] = {}
    ctx = pipeline.apply_streaming(
        img,
        {},
        on_frame=lambda i, out, c: received.setdefault(i, out.copy()),
    )
    streamed = np.stack([received[i] for i in range(stack.shape[0])])

    assert "clahe_range" in ctx
    np.testing.assert_allclose(streamed, eager, atol=1e-6)


def test_measure_clahe_range_reuses_auto_inpaint_detect_mask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLAHE range samples must not auto-inpaint the complete FP rectangle."""
    rng = np.random.default_rng(seed=20260801)
    stack = rng.uniform(0.2, 1.0, size=(5, 8, 8)).astype(np.float32)
    stack_path = tmp_path / "auto_inpaint_clahe_range.tif"
    tifffile.imwrite(str(stack_path), stack)

    fp_step = FixedPatternRemovalStep(
        roi_x=2,
        roi_y=2,
        roi_width=4,
        roi_height=4,
        mode="auto_inpaint",
        n_sample_frames=5,
        threshold_dilate=0,
    )
    detected_mask = np.zeros((8, 8), dtype=bool)
    detected_mask[3, 4] = True
    monkeypatch.setattr(
        fp_step,
        "detect_contam_mask",
        lambda samples, roi_mask: detected_mask,
    )

    original_apply = fp_step.apply
    masks_seen_by_range_samples: list[object] = []

    def record_apply(frame: np.ndarray, ctx: dict) -> np.ndarray:
        if frame.ndim == 2:
            masks_seen_by_range_samples.append(
                ctx.get("fixed_pattern_detect_mask")
            )
        return original_apply(frame, ctx)

    monkeypatch.setattr(fp_step, "apply", record_apply)
    pipeline = ProcessingPipeline(
        steps=[
            fp_step,
            CLAHEStep(clip_limit=2.0, tile_grid=2),
        ]
    )
    img = ImageStack.from_path(stack_path)

    measured_ctx = pipeline.measure_fixed_pattern(img, {})
    measured_ctx = pipeline.measure_clahe_range(img, measured_ctx)

    assert len(masks_seen_by_range_samples) == stack.shape[0]
    assert all(mask is detected_mask for mask in masks_seen_by_range_samples)
    assert "clahe_range" in measured_ctx


def test_streaming_clahe_with_temporal_uses_common_range(tmp_path: Path) -> None:
    """Compare temporal-average and CLAHE outputs for a time-constant stack.

    Range sampling passes individual frames through TemporalAverage
    unchanged, whereas the array path measures the post-average range.
    This constant input checks output agreement within tolerance and the
    presence of clahe_range in the returned context.
    """
    rng = np.random.default_rng(seed=7)
    frame = (0.5 + 0.05 * rng.standard_normal((16, 16))).astype(np.float32)
    stack = np.stack([frame] * 6, axis=0)
    stack_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(stack_path), stack)

    pipeline = ProcessingPipeline(
        steps=[
            TemporalAverageStep(n_frames=3, mode="centered"),
            CLAHEStep(clip_limit=2.0, tile_grid=2),
        ]
    )

    eager = pipeline.apply(stack.copy(), ctx={})

    img = ImageStack.from_path(stack_path)
    received: dict[int, np.ndarray] = {}
    ctx = pipeline.apply_streaming_with_temporal(
        img,
        {},
        on_frame=lambda i, out, c: received.setdefault(i, out.copy()),
    )
    streamed = np.stack([received[i] for i in range(stack.shape[0])])

    assert "clahe_range" in ctx
    np.testing.assert_allclose(streamed, eager, atol=1e-5)


# ============================================================
# Measurement-phase progress and cancellation
# ============================================================

def test_measure_fixed_pattern_progress_cb(tmp_path: Path) -> None:
    H, W, T = 12, 12, 10
    rng = np.random.default_rng(1)
    stack = 1.0 + rng.normal(0, 0.05, size=(T, H, W)).astype(np.float32)
    stack_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(stack_path), stack)

    pipeline = ProcessingPipeline(
        steps=[
            FixedPatternRemovalStep(
                roi_x=2, roi_y=2, roi_width=4, roi_height=4,
                mode="subtract", n_sample_frames=6,
            ),
        ]
    )
    img = ImageStack.from_path(stack_path)
    calls: list[tuple[int, int]] = []
    pipeline.measure_fixed_pattern(
        img, {}, progress_cb=lambda cur, total: calls.append((cur, total)),
    )
    assert calls, "progress_cb was never invoked"
    assert all(total == 6 for _cur, total in calls)
    assert [c for c, _t in calls] == list(range(1, 7))


def test_measure_fixed_pattern_cancel_stops_sample_loop(tmp_path: Path) -> None:
    H, W, T = 12, 12, 10
    rng = np.random.default_rng(2)
    stack = 1.0 + rng.normal(0, 0.05, size=(T, H, W)).astype(np.float32)
    stack_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(stack_path), stack)

    pipeline = ProcessingPipeline(
        steps=[
            FixedPatternRemovalStep(
                roi_x=2, roi_y=2, roi_width=4, roi_height=4,
                mode="subtract", n_sample_frames=8,
            ),
        ]
    )
    img = ImageStack.from_path(stack_path)
    counter = {"n": 0}
    calls: list[tuple[int, int]] = []

    def cancel_after_three() -> bool:
        counter["n"] += 1
        return counter["n"] > 3

    ctx = pipeline.measure_fixed_pattern(
        img, {}, cancel=cancel_after_three,
        progress_cb=lambda cur, total: calls.append((cur, total)),
    )
    # Stops partway through the 8-sample loop: fewer progress_cb calls than
    # samples, and no fixed_pattern_map (the loop never reached np.stack).
    assert 0 < len(calls) < 8
    assert "fixed_pattern_map" not in ctx


def test_measure_clahe_range_progress_cb(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    stack = 0.5 + 0.05 * rng.standard_normal((7, 16, 16)).astype(np.float32)
    stack_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(stack_path), stack)

    pipeline = ProcessingPipeline(steps=[CLAHEStep(clip_limit=2.0, tile_grid=2)])
    img = ImageStack.from_path(stack_path)
    calls: list[tuple[int, int]] = []
    ctx = pipeline.measure_clahe_range(
        img, {}, progress_cb=lambda cur, total: calls.append((cur, total)),
    )
    assert calls
    assert all(total == 7 for _cur, total in calls)  # all 7 frames sampled
    assert "clahe_range" in ctx


def test_measure_clahe_range_cancel_stops_sample_loop(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    stack = 0.5 + 0.05 * rng.standard_normal((10, 16, 16)).astype(np.float32)
    stack_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(stack_path), stack)

    pipeline = ProcessingPipeline(steps=[CLAHEStep(clip_limit=2.0, tile_grid=2)])
    img = ImageStack.from_path(stack_path)
    counter = {"n": 0}

    def cancel_after_two() -> bool:
        counter["n"] += 1
        return counter["n"] > 2

    ctx = pipeline.measure_clahe_range(img, {}, cancel=cancel_after_two)
    assert "clahe_range" not in ctx  # bailed out before finishing the sample loop


def test_apply_streaming_phase_progress_cb_reports_both_phases(tmp_path: Path) -> None:
    """apply_streaming's phase_progress_cb surfaces measure_fixed_pattern and
    measure_clahe_range progress before the per-frame loop starts."""
    H, W, T = 12, 12, 8
    rng = np.random.default_rng(5)
    stack = 1.0 + rng.normal(0, 0.05, size=(T, H, W)).astype(np.float32)
    stack_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(stack_path), stack)

    pipeline = ProcessingPipeline(
        steps=[
            FixedPatternRemovalStep(
                roi_x=2, roi_y=2, roi_width=4, roi_height=4,
                mode="subtract", n_sample_frames=4,
            ),
            CLAHEStep(clip_limit=2.0, tile_grid=2),
        ]
    )
    img = ImageStack.from_path(stack_path)
    phases: list[tuple[str, int, int]] = []
    pipeline.apply_streaming(
        img, {},
        on_frame=lambda i, out, c: None,
        phase_progress_cb=lambda phase, cur, total: phases.append((phase, cur, total)),
    )
    seen_phases = {p for p, _c, _t in phases}
    assert seen_phases == {"fixed_pattern", "clahe_range"}
    # fixed_pattern is measured (and reported) before clahe_range
    first_clahe = next(i for i, (p, _c, _t) in enumerate(phases) if p == "clahe_range")
    assert all(p == "fixed_pattern" for p, _c, _t in phases[:first_clahe])


def test_apply_streaming_cancel_during_measure_phase_sets_cancelled(tmp_path: Path) -> None:
    """Cancellation during fixed-pattern sampling sets _cancelled
    and prevents the per-frame loop from starting."""
    H, W, T = 12, 12, 10
    rng = np.random.default_rng(6)
    stack = 1.0 + rng.normal(0, 0.05, size=(T, H, W)).astype(np.float32)
    stack_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(stack_path), stack)

    pipeline = ProcessingPipeline(
        steps=[
            FixedPatternRemovalStep(
                roi_x=2, roi_y=2, roi_width=4, roi_height=4,
                mode="subtract", n_sample_frames=8,
            ),
        ]
    )
    img = ImageStack.from_path(stack_path)
    counter = {"n": 0}

    def cancel_mid_sample_loop() -> bool:
        counter["n"] += 1
        # Cancel partway through the 8-sample FP loop (well before it could
        # finish and reach the post-phase cancel() checks in apply_streaming).
        return counter["n"] > 3

    received: list[int] = []
    ctx = pipeline.apply_streaming(
        img, {},
        on_frame=lambda i, out, c: received.append(i),
        cancel=cancel_mid_sample_loop,
    )
    assert ctx.get("_cancelled") is True
    assert received == []  # never reached the per-frame loop
    assert "fixed_pattern_map" not in ctx
