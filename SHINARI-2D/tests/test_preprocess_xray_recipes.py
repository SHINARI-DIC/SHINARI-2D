"""Tests for X-ray OD preprocessing recipes, 2-stage temporal streaming, and fixed uint16 export."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile

from src.core.dic_engine import DICParameters, DICResult
from src.core.imaging import is_preprocessed_od_folder, run_imaging
from src.core.io_handler import ProjectFile
from src.preprocess.background_loader import load_background_snapshot
from src.preprocess.batch import BatchTask, run_batch
from src.preprocess.exporters import TiffFolderWriter, TiffStackWriter
from src.preprocess.pipeline import ProcessingPipeline, resolve_frame_indices
from src.preprocess.stack_io import ImageStack
from src.preprocess.steps import (
    BCAdjustStep,
    FixedUint16EncodingStep,
    GaussianBlurStep,
    I0CorrectionStep,
    LogTransformStep,
    OpticalDensityStep,
    SpatialSelfBackgroundStep,
    TemporalAverageStep,
    TemporalSpikeRemovalStep,
)
from src.preprocess.steps import fixed_uint16_encoding as fixed_mod
from src.preprocess.steps.base import (
    FixedUint16CombinationError,
    FixedUint16RangeError,
    InvalidBackgroundPixelsError,
)


def _write_uint16_series(
    folder: Path,
    arrays: list[np.ndarray],
    *,
    start_num: int = 1,
    prefix: str = "frame_",
    digits: int = 6,
) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for k, arr in enumerate(arrays):
        p = folder / f"{prefix}{start_num + k:0{digits}d}.tif"
        tifffile.imwrite(str(p), np.asarray(arr, dtype=np.uint16), photometric="minisblack")
        paths.append(p)
    return paths


def test_temporal_spike_removal_uint16_no_underflow_and_raw_boundaries():
    # Base signal ~50 counts; threshold = 16 + floor(50/32) = 17.
    frames = np.full((5, 9, 9), 50, dtype=np.uint16)
    # Interior bright spike at t=2, (4,5) -> 100 - 50 = 50 > 17
    frames[2, 4, 5] = 100
    # Raw boundary frames (t=0 and t=4) also have bright outliers that MUST pass through unchanged.
    frames[0, 2, 2] = 500
    frames[4, 2, 2] = 500
    # Consecutive bright spots across t=1 and t=2 at (1,1) are not isolated single exposures.
    frames[1, 1, 1] = 200
    frames[2, 1, 1] = 200

    step = TemporalSpikeRemovalStep(spatial_ksize=3, base_offset=16.0, median_divisor=32.0, polarity="bright")
    ctx: dict = {}
    out = step.apply(frames, ctx)
    assert out.dtype == np.float32
    # Interior spike replaced with 50.0, boundary & multi-frame spots untouched
    assert float(out[2, 4, 5]) == pytest.approx(50.0)
    assert float(out[0, 2, 2]) == pytest.approx(500.0)
    assert float(out[4, 2, 2]) == pytest.approx(500.0)
    assert float(out[2, 1, 1]) == pytest.approx(200.0)

    # Dark/both mode and uint16 no-underflow verification
    dark_frames = np.full((3, 9, 9), 100, dtype=np.uint16)
    dark_frames[1, 3, 4] = 5  # med=100, th=16+floor(100/32)=19, med-cur=95 > 19
    dark_step = TemporalSpikeRemovalStep(polarity="dark")
    # Also ensure bright mode does NOT misclassify dark drop via uint16 underflow!
    bright_on_dark = TemporalSpikeRemovalStep(polarity="bright").apply(dark_frames, {})
    assert float(bright_on_dark[1, 3, 4]) == pytest.approx(5.0)
    dark_out = dark_step.apply(dark_frames, {"collect_diagnostics": True})
    assert float(dark_out[1, 3, 4]) == pytest.approx(100.0)

    # Single 2D frame without neighbors passes through and flags unassessed
    single_ctx: dict = {}
    single_out = step.apply(frames[2], single_ctx)
    assert np.array_equal(single_out, frames[2].astype(np.float32))
    assert single_ctx.get("diag_spike_unassessed") is True
    assert single_ctx.get("center_bright_spike_pixels") is None


def test_temporal_average_gaussian_and_uniform_backward_compat():
    # Uniform backward compatibility: to_dict omits sigma_frames; from_dict restores old 3-key JSON
    old_json = {"n_frames": 7, "mode": "centered", "weights": "uniform"}
    u_step = TemporalAverageStep.from_dict(old_json)
    assert u_step.to_dict() == old_json
    assert "sigma_frames" not in u_step.to_dict()
    assert u_step.sigma_frames == pytest.approx(0.5)

    # Gaussian mode serializes sigma_frames and matches explicit boundary renormalization
    g_step = TemporalAverageStep(n_frames=7, mode="centered", weights="gaussian", sigma_frames=0.5)
    assert g_step.to_dict()["sigma_frames"] == pytest.approx(0.5)

    arr = np.arange(10, dtype=np.float32)[:, None, None] * np.ones((1, 4, 4), dtype=np.float32)
    out = g_step.apply(arr, {})
    # At boundary t=0, available indices are [0, 1, 2, 3] (offsets 0, 1, 2, 3)
    raw_w0 = np.exp(-0.5 * (np.array([0, 1, 2, 3], dtype=np.float64) / 0.5) ** 2)
    w0 = (raw_w0 / raw_w0.sum()).astype(np.float32)
    expected_0 = float(np.sum(np.array([0, 1, 2, 3], dtype=np.float32) * w0))
    assert float(out[0, 0, 0]) == pytest.approx(expected_0, rel=1e-6, abs=1e-6)


def test_optical_density_sample_floor_folder_slice_and_invalid_bg(tmp_path: Path):
    # Folder slice: 20 frames 1..20; test step=4 (1, 5, 9, 13, 17 = 5 frames)
    bg_dir = tmp_path / "bg"
    bg_imgs = [np.full((8, 8), 100.0 + k, dtype=np.uint16) for k in range(20)]
    _write_uint16_series(bg_dir, bg_imgs)

    od = OpticalDensityStep(
        bg_path=str(bg_dir),
        bg_start_1based=1,
        bg_end_1based=17,
        bg_step=4,
        sample_floor=1.0,
    )
    sample = np.full((8, 8), 0.0, dtype=np.float32)
    sample[0, 0] = 50.0
    out = od.apply(sample, {})

    # Expected background average of indices [0, 4, 8, 12, 16] => 100,104,108,112,116 => mean 108.0
    expected_zero = float(np.log(np.float32(108.0)) - np.log(np.float32(1.0)))
    expected_50 = float(np.log(np.float32(108.0)) - np.log(np.float32(50.0)))
    assert float(out[1, 1]) == pytest.approx(expected_zero, abs=1e-6)
    assert float(out[0, 0]) == pytest.approx(expected_50, abs=1e-6)

    # Confirm difference from LogTransformStep at low/zero intensity
    log_out = LogTransformStep(norm=108.0, clip_min=1e-6, sign="negative").apply(sample, {})
    assert abs(float(log_out[1, 1]) - float(out[1, 1])) > 1.0

    # Non-positive background pixel triggers InvalidBackgroundPixelsError with coordinates
    bad_bg_path = tmp_path / "bad_bg.tif"
    bad_bg = np.full((8, 8), 100.0, dtype=np.float32)
    bad_bg[3, 5] = 0.0
    bad_bg[4, 2] = -1.0
    tifffile.imwrite(str(bad_bg_path), bad_bg, photometric="minisblack")
    with pytest.raises(InvalidBackgroundPixelsError) as excinfo:
        load_background_snapshot(str(bad_bg_path))
    assert excinfo.value.invalid_count == 2
    assert (5, 3) in excinfo.value.sample_coords
    assert (2, 4) in excinfo.value.sample_coords


def test_spatial_self_background_and_fixed_uint16_encoding_and_codecs(tmp_path: Path, monkeypatch):
    rng = np.random.default_rng(42)
    od = (rng.normal(0.0, 0.15, (32, 48)).astype(np.float32)) + np.linspace(0.1, 0.5, 48, dtype=np.float32)

    # Mode 1: subtract_2d_then_smooth_2d
    s1 = SpatialSelfBackgroundStep(
        mode="subtract_2d_then_smooth_2d",
        bg_sigma=6.0,
        bg_ksize=15,
        smooth_sigma=1.2,
        smooth_ksize=5,
    )
    ctx1: dict = {"collect_diagnostics": True}
    out1 = s1.apply(od, ctx1)
    bg1_ref = cv2.GaussianBlur(od, (15, 15), sigmaX=6.0, sigmaY=6.0, borderType=cv2.BORDER_REFLECT_101)
    diff1_ref = cv2.subtract(od, bg1_ref)
    out1_ref = cv2.GaussianBlur(diff1_ref, (5, 5), sigmaX=1.2, sigmaY=1.2, borderType=cv2.BORDER_REFLECT_101)
    assert np.array_equal(out1, out1_ref)
    assert np.array_equal(ctx1["diag_removed_background"], bg1_ref)

    # Mode 2: smooth_2d_then_subtract_x1d
    s2 = SpatialSelfBackgroundStep(
        mode="smooth_2d_then_subtract_x1d",
        bg_sigma=4.0,
        bg_ksize=15,
        smooth_sigma=2.0,
        smooth_ksize=0,
    )
    out2 = s2.apply(od, {})
    a_ref = cv2.GaussianBlur(od, (0, 0), sigmaX=2.0, sigmaY=2.0, borderType=cv2.BORDER_REFLECT_101)
    kx = cv2.getGaussianKernel(15, 4.0, cv2.CV_32F)
    ky = np.ones((1, 1), dtype=np.float32)
    bg2_ref = cv2.sepFilter2D(a_ref, cv2.CV_32F, kx, ky, borderType=cv2.BORDER_REFLECT_101)
    out2_ref = np.subtract(a_ref, bg2_ref).astype(np.float32, copy=False)
    assert np.array_equal(out2, out2_ref)

    # FixedUint16EncodingStep: out-of-range and NaN raise immediately
    enc = FixedUint16EncodingStep(compression_mode="deflate_pred2")
    with pytest.raises(FixedUint16RangeError) as oor:
        enc.apply(np.full((8, 8), 10.0, dtype=np.float32), {})
    assert oor.value.reason == "out_of_range"
    bad = np.zeros((8, 8), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(FixedUint16RangeError) as nf:
        enc.apply(bad, {})
    assert nf.value.reason == "nonfinite"

    # Conflict checks: I0 save_uint16, trailing value-modifying step, and missing imagecodecs
    p_conflict = ProcessingPipeline([I0CorrectionStep(save_uint16=True), FixedUint16EncodingStep()])
    with pytest.raises(FixedUint16CombinationError) as c1:
        fixed_mod.resolve_fixed_uint16_plan(p_conflict)
    assert c1.value.reason == FixedUint16CombinationError.REASON_CONFLICT_I0_UINT16

    p_order = ProcessingPipeline([FixedUint16EncodingStep(), GaussianBlurStep()])
    with pytest.raises(FixedUint16CombinationError) as c2:
        fixed_mod.resolve_fixed_uint16_plan(p_order)
    assert c2.value.reason == FixedUint16CombinationError.REASON_OTHER_STEP_AFTER
    assert c2.value.conflict_step_name == "gaussian_blur"

    # Trailing BCAdjustStep IS allowed
    p_bc_ok = ProcessingPipeline([FixedUint16EncodingStep(), BCAdjustStep()])
    plan_ok = fixed_mod.resolve_fixed_uint16_plan(p_bc_ok, require_codec=False)
    assert plan_ok is not None and plan_ok.bc_after_encoding is True

    monkeypatch.setattr(fixed_mod, "has_imagecodecs", lambda: False)
    with pytest.raises(FixedUint16CombinationError) as c3:
        fixed_mod.resolve_fixed_uint16_plan(ProcessingPipeline([FixedUint16EncodingStep(compression_mode="deflate_pred2")]), require_codec=True)
    assert c3.value.reason == FixedUint16CombinationError.REASON_IMAGECODECS_UNAVAILABLE

    monkeypatch.undo()

    # Round-trip across all 3 compression modes via TiffFolderWriter
    for mode, exp_comp, exp_pred in (
        ("deflate_pred2", (8, 32946), 2),
        ("deflate", (8, 32946), 1),
        ("none", (1,), 1),
    ):
        plan = FixedUint16EncodingStep(compression_mode=mode)
        pipe_m = ProcessingPipeline([plan, BCAdjustStep()])
        resolved = fixed_mod.resolve_fixed_uint16_plan(pipe_m, require_codec=True)
        out_dir = tmp_path / f"out_{mode}"
        encoded = plan.apply(out1, {})
        with TiffFolderWriter(out_dir) as w:
            w.set_fixed_uint16_output(resolved)
            w.set_display_range(float(encoded.min()), float(encoded.max()))
            w.write_frame(0, encoded, frame_ctx={"source_name": "frame_000010.tif", "output_phase_1based": 1})
        written = out_dir / "frame_000010.tif"
        assert written.is_file()
        with tifffile.TiffFile(str(written)) as tif:
            assert len(tif.pages) == 1
            pg = tif.pages[0]
            assert int(pg.compression) in exp_comp
            assert int(getattr(pg, "predictor", 1)) == exp_pred
            desc = json.loads(pg.description)
            assert desc["source_TIFF"] == 10
            assert desc["phase"] == 1
            assert desc["method"] == plan.recipe_id
            assert np.array_equal(pg.asarray(), encoded.astype(np.uint16))


def test_composed_two_stage_cut_range_reads_once_and_matches_full_run(tmp_path: Path):
    rng = np.random.default_rng(7)
    raw_dir = tmp_path / "raw"
    bg_dir = tmp_path / "bg"
    bg_arrs = [rng.integers(500, 700, size=(24, 32), dtype=np.uint16) for _ in range(5)]
    _write_uint16_series(bg_dir, bg_arrs)

    raw_arrs = [rng.integers(300, 600, size=(24, 32), dtype=np.uint16) for _ in range(20)]
    raw_arrs[1][4, 4] = 950  # bright spike near the left boundary of frame 5!
    _write_uint16_series(raw_dir, raw_arrs, start_num=1)

    pipe = ProcessingPipeline([
        TemporalSpikeRemovalStep(spatial_ksize=3, base_offset=16.0, median_divisor=32.0, polarity="bright"),
        TemporalAverageStep(n_frames=7, mode="centered", weights="gaussian", sigma_frames=0.5),
        OpticalDensityStep(bg_path=str(bg_dir), bg_start_1based=1, bg_end_1based=5, bg_step=1),
        SpatialSelfBackgroundStep(mode="subtract_2d_then_smooth_2d", bg_sigma=4.0, bg_ksize=11, smooth_sigma=1.0, smooth_ksize=5),
        FixedUint16EncodingStep(compression_mode="deflate_pred2", preserve_source_filenames=True),
        BCAdjustStep(),
    ])

    # Run 1: Full run on all 20 frames
    out_full = tmp_path / "out_full"
    res_full = run_batch(pipe, [BatchTask(name="full", input_path=raw_dir, output_tiff_folder=out_full)], fps=30.0)
    assert res_full[0].status == "ok" and res_full[0].n_frames_written == 20

    # Run 2: Cut range 1-based 6..15 (0-based 5..14), plus read counter verification
    out_cut = tmp_path / "out_cut"
    res_cut = run_batch(
        pipe,
        [BatchTask(name="cut", input_path=raw_dir, output_tiff_folder=out_cut, frame_start_1based=6, frame_end_1based=15)],
        fps=30.0,
    )
    assert res_cut[0].status == "ok" and res_cut[0].n_frames_written == 10
    assert (out_cut / ".shinari_preprocess_manifest.json").is_file()
    assert is_preprocessed_od_folder(out_cut)

    # Output pixels for 000006..000015 MUST equal full run!
    for num in range(6, 16):
        fname = f"frame_{num:06d}.tif"
        assert (out_cut / fname).is_file()
        assert np.array_equal(tifffile.imread(str(out_cut / fname)), tifffile.imread(str(out_full / fname)))
    # Frame 6 (1-based) used temporal [3..9] and raw_input [2..10]
    with tifffile.TiffFile(str(out_cut / "frame_000006.tif")) as tif:
        desc = json.loads(tif.pages[0].description)
        assert desc["source_TIFF"] == 6
        assert desc["phase"] == 1
        assert desc["temporal_first"] == 3 and desc["temporal_last"] == 9
        assert desc["raw_input_first"] == 2 and desc["raw_input_last"] == 10

    # Run 3: Truncated input (frames 6..15 only) differs on frame 6 because left raw context was dropped
    trunc_dir = tmp_path / "trunc"
    _write_uint16_series(trunc_dir, raw_arrs[5:15], start_num=6)
    out_trunc = tmp_path / "out_trunc"
    run_batch(pipe, [BatchTask(name="trunc", input_path=trunc_dir, output_tiff_folder=out_trunc)], fps=30.0)
    assert not np.array_equal(tifffile.imread(str(out_cut / "frame_000006.tif")), tifffile.imread(str(out_trunc / "frame_000006.tif")))

    # Verify bounded cache and single read per raw frame on 40 frames
    class _CountingFrames:
        def __init__(self, n: int) -> None:
            self.n_frames = n
            self.reads = 0

        def get_frame(self, i: int) -> np.ndarray:
            self.reads += 1
            return np.full((24, 32), 400 + (i % 5), dtype=np.float32)

        def frame_name(self, i: int) -> str:
            return f"frame_{i + 1:06d}.tif"

    counting = _CountingFrames(40)
    seq = pipe.composed_sequence(counting)
    assert seq.cache_limits[0] <= 9  # 1 + (3 - 1) + (7 - 1)
    assert seq.cache_limits[1] <= 7  # 1 + (7 - 1)
    counting.reads = 0  # Reset reads used during _prepare() (ref_slice=0)
    for idx in range(40):
        seq.frame(idx)
    assert counting.reads == 40

    pipe_no_bc = ProcessingPipeline([s for s in pipe.steps if not isinstance(s, BCAdjustStep)])
    counting_no_bc = _CountingFrames(40)
    seq_no_bc = pipe_no_bc.composed_sequence(counting_no_bc)
    for idx in range(40):
        seq_no_bc.frame(idx)
    assert counting_no_bc.reads == 40


def test_fixed_uint16_output_path_length_budget_and_dicproj_provenance(tmp_path: Path):
    # Path length budget: under 100 UTF-16 root, staged child path <= 220
    # and relative staging + frame suffix <= 120 UTF-16 units.
    root_len = 100
    base = str(tmp_path)
    pad_len = max(1, root_len - len(base) - 1)
    sim_root = tmp_path / ("r" * pad_len)
    out_folder = sim_root / "series01_proc"
    staged_example = out_folder.parent / ".shinari-output-transaction-0123456789abcdef0123456789abcdef" / "new" / "0000-out" / "frame_000065.tif"
    rel_part = str(staged_example.relative_to(sim_root))
    assert len(rel_part.encode("utf-16-le")) // 2 <= 120
    assert len(str(staged_example).encode("utf-16-le")) // 2 <= 220

    # Verify run_imaging honors FixedUint16EncodingStep + OpticalDensityStep folder slice
    bg_dir = tmp_path / "img_bg"
    raw_dir = tmp_path / "img_raw"
    _write_uint16_series(bg_dir, [np.full((16, 16), 500, dtype=np.uint16) for _ in range(4)])
    _write_uint16_series(raw_dir, [np.full((16, 16), 450 + k, dtype=np.uint16) for k in range(4)], start_num=65)
    pipe = ProcessingPipeline([
        OpticalDensityStep(bg_path=str(bg_dir), bg_start_1based=1, bg_end_1based=4, bg_step=1),
        FixedUint16EncodingStep(preserve_source_filenames=True),
        BCAdjustStep(),
    ])
    out_cache = tmp_path / "img_cache"
    res = run_imaging(raw_dir, pipe.to_json(), out_dir=out_cache)
    assert res.ok and res.n_frames == 4
    assert (out_cache / "frame_000065.tif").is_file()
    res_reuse = run_imaging(raw_dir, pipe.to_json(), out_dir=out_cache)
    assert res_reuse.ok and res_reuse.from_cache and res_reuse.n_frames == 4

    # Verify .dicproj source_frame_provenance records RLE runs and spot TIFF metadata without heavy decoding
    proj_path = tmp_path / "sample.dicproj"
    gx, gy = np.meshgrid(np.arange(2, dtype=np.float32), np.arange(2, dtype=np.float32))
    dummy_res = [
        DICResult(
            displacements=np.zeros((2, 2, 2), dtype=np.float32),
            correlation=np.ones((2, 2), dtype=np.float32),
            exx=np.zeros((2, 2), dtype=np.float32),
            eyy=np.zeros((2, 2), dtype=np.float32),
            exy=np.zeros((2, 2), dtype=np.float32),
            grid_x=gx,
            grid_y=gy,
        )
    ]
    ProjectFile.save(
        str(proj_path),
        preset={"subset_size": 21},
        results=dummy_res,
        source_path=str(out_cache),
        source_mode="folder",
    )
    loaded = ProjectFile.load(str(proj_path))
    prov = loaded.source_frame_provenance
    assert prov is not None
    assert prov["n_files"] == 4
    assert prov["runs"] == [{"prefix": "frame_", "suffix": ".tif", "digits": 6, "start": 65, "count": 4}]
    assert any(item.get("source_TIFF") == 65 for item in prov.get("spot_tiff_descriptions", []))

    # Missing source_path must not break ProjectFile.save
    proj_missing = tmp_path / "missing_src.dicproj"
    ProjectFile.save(
        str(proj_missing),
        preset={"subset_size": 21},
        results=dummy_res,
        source_path=str(tmp_path / "does_not_exist"),
        source_mode="folder",
    )
    assert ProjectFile.load(str(proj_missing)).source_frame_provenance is None


# ---------------------------------------------------------------------------
# 1.28.1: Gaussian blur subtraction widths follow sigma; sigma 0 means "off"
# ---------------------------------------------------------------------------

_COMMON16_SPATIAL = {
    "mode": "subtract_2d_then_smooth_2d", "bg_sigma": 48.0, "bg_ksize": 385,
    "smooth_sigma": 1.2, "smooth_ksize": 11, "border_mode": "reflect101",
}
_X1D_SPATIAL = {
    "mode": "smooth_2d_then_subtract_x1d", "bg_sigma": 12.0, "bg_ksize": 97,
    "smooth_sigma": 3.4, "smooth_ksize": 0, "border_mode": "reflect101",
}


def test_spatial_self_background_auto_width_matches_explicit_widths():
    rng = np.random.default_rng(0)
    frame = (rng.random((128, 160)) * 1000.0).astype(np.float32)
    cases = [
        dict(mode="subtract_2d_then_smooth_2d", bg_sigma=48.0, bg_ksize=385, smooth_sigma=1.2, smooth_ksize=11),
        dict(mode="smooth_2d_then_subtract_x1d", bg_sigma=12.0, bg_ksize=97, smooth_sigma=3.4, smooth_ksize=0),
        dict(mode="smooth_2d_then_subtract_x1d", bg_sigma=12.0, bg_ksize=97, smooth_sigma=3.4, smooth_ksize=29),
    ]
    for case in cases:
        explicit = SpatialSelfBackgroundStep(**case).apply(frame, {})
        auto = SpatialSelfBackgroundStep(**dict(case, bg_ksize=0, smooth_ksize=0)).apply(frame, {})
        assert np.array_equal(explicit, auto), case

    # (f) the display helper returns the widths OpenCV derives.
    assert SpatialSelfBackgroundStep(bg_sigma=48.0, smooth_sigma=1.2).auto_ksize("bg") == 385
    assert SpatialSelfBackgroundStep(bg_sigma=48.0, smooth_sigma=1.2).auto_ksize("smooth") == 11
    x1d = SpatialSelfBackgroundStep(mode="smooth_2d_then_subtract_x1d", bg_sigma=12.0, smooth_sigma=3.4)
    assert x1d.auto_ksize("bg") == 97
    assert x1d.auto_ksize("smooth") == 29
    assert SpatialSelfBackgroundStep(smooth_sigma=0.0).auto_ksize("smooth") == 0
    with pytest.raises(ValueError):
        x1d.auto_ksize("other")


def test_spatial_self_background_smooth_sigma_zero_is_off_and_bg_sigma_zero_rejected():
    rng = np.random.default_rng(1)
    frame = (rng.random((64, 80)) * 255.0).astype(np.float32)
    bg = cv2.GaussianBlur(frame, (0, 0), sigmaX=12.0, sigmaY=12.0, borderType=cv2.BORDER_REFLECT_101)
    expected = cv2.subtract(frame, bg)
    for sk in (0, 11):
        out = SpatialSelfBackgroundStep(bg_sigma=12.0, bg_ksize=0, smooth_sigma=0.0, smooth_ksize=sk).apply(frame, {})
        assert np.array_equal(out, expected), sk
    # Horizontal-only: no smoothing before the row-wise subtraction.
    x1d_out = SpatialSelfBackgroundStep(
        mode="smooth_2d_then_subtract_x1d", bg_sigma=4.0, smooth_sigma=0.0, smooth_ksize=7
    ).apply(frame, {})
    kx = cv2.getGaussianKernel(33, 4.0, cv2.CV_32F)
    row_bg = cv2.sepFilter2D(
        frame, cv2.CV_32F, kx, np.ones((1, 1), np.float32), borderType=cv2.BORDER_REFLECT_101
    )
    assert np.array_equal(x1d_out, np.subtract(frame, row_bg).astype(np.float32))

    # (c) bg_sigma 0 is rejected on load and on apply.
    with pytest.raises(ValueError):
        SpatialSelfBackgroundStep.from_dict(dict(_COMMON16_SPATIAL, bg_sigma=0.0))
    with pytest.raises(ValueError):
        SpatialSelfBackgroundStep(bg_sigma=0.0).apply(frame, {})


def test_spatial_self_background_serialization_is_unchanged():
    # (d) the menu default still writes the same six keys, with automatic widths.
    # Since 1.28.2 it does not smooth (smooth_sigma 0): on the truth images
    # σ1.2 raised the parabolic-peak error and helped only noisy images.
    default = SpatialSelfBackgroundStep()
    assert default.to_dict() == {
        "mode": "subtract_2d_then_smooth_2d", "bg_sigma": 48.0, "bg_ksize": 0,
        "smooth_sigma": 0.0, "smooth_ksize": 0, "border_mode": "reflect101",
    }
    filled = SpatialSelfBackgroundStep.from_dict({})
    assert filled.to_dict() == default.to_dict()
    # A file without smooth_sigma loads as no smoothing; other keys are kept.
    no_smooth_key = {k: v for k, v in _COMMON16_SPATIAL.items() if k != "smooth_sigma"}
    loaded = SpatialSelfBackgroundStep.from_dict(no_smooth_key)
    assert loaded.smooth_sigma == 0.0
    assert loaded.bg_sigma == _COMMON16_SPATIAL["bg_sigma"]
    assert loaded.bg_ksize == _COMMON16_SPATIAL["bg_ksize"]
    # (e) the preset parameters round-trip unchanged.
    for params in (_COMMON16_SPATIAL, _X1D_SPATIAL):
        assert SpatialSelfBackgroundStep.from_dict(dict(params)).to_dict() == params


# ---------------------------------------------------------------------------
# 1.28.1: the ring-buffer path records the same names and provenance
# ---------------------------------------------------------------------------

def _window_pipeline(bg_dir: Path, *, fixed: bool = True) -> ProcessingPipeline:
    steps = [
        TemporalAverageStep(n_frames=3, mode="centered", weights="uniform"),
        OpticalDensityStep(bg_path=str(bg_dir), bg_start_1based=1, bg_end_1based=0, bg_step=1),
        SpatialSelfBackgroundStep(mode="smooth_2d_then_subtract_x1d", bg_sigma=4.0, smooth_sigma=1.0),
    ]
    if fixed:
        steps.append(FixedUint16EncodingStep(compression_mode="none", preserve_source_filenames=True))
    steps.append(BCAdjustStep())
    return ProcessingPipeline(steps)


def _read_folder(folder: Path) -> dict:
    out = {}
    for path in sorted(folder.glob("*.tif")):
        with tifffile.TiffFile(str(path)) as tif:
            page = tif.pages[0]
            out[path.name] = (page.asarray(), page.description)
    return out


def test_window_path_without_range_keeps_source_names_and_provenance(tmp_path: Path):
    rng = np.random.default_rng(11)
    raw_dir, bg_dir = tmp_path / "raw", tmp_path / "bg"
    _write_uint16_series(bg_dir, [rng.integers(560, 640, size=(48, 64)) for _ in range(4)])
    _write_uint16_series(
        raw_dir, [rng.integers(300, 520, size=(48, 64)) for _ in range(12)], prefix="Hyd_", digits=4
    )
    pipe = _window_pipeline(bg_dir)
    assert not pipe.requires_composed_sequence()

    # (a) default range (ring-buffer path) and an explicit range give the same files.
    out_default, out_explicit = tmp_path / "out_default", tmp_path / "out_explicit"
    res = run_batch(pipe, [BatchTask(name="d", input_path=raw_dir, output_tiff_folder=out_default)], fps=30.0)
    assert res[0].status == "ok", res[0].message
    res = run_batch(
        pipe,
        [BatchTask(name="e", input_path=raw_dir, output_tiff_folder=out_explicit, frame_end_1based=12)],
        fps=30.0,
    )
    assert res[0].status == "ok", res[0].message
    default_files, explicit_files = _read_folder(out_default), _read_folder(out_explicit)
    assert sorted(default_files) == [f"Hyd_{k:04d}.tif" for k in range(1, 13)]
    assert sorted(default_files) == sorted(explicit_files)
    for name in default_files:
        assert np.array_equal(default_files[name][0], explicit_files[name][0]), name
        assert json.loads(default_files[name][1]) == json.loads(explicit_files[name][1]), name
    first = json.loads(default_files["Hyd_0001.tif"][1])
    assert first["source_name"] == "Hyd_0001.tif" and first["source_TIFF"] == 1
    assert first["temporal_first"] == 1 and first["temporal_last"] == 2
    assert first["raw_input_first"] == 1 and first["raw_input_last"] == 2
    middle = json.loads(default_files["Hyd_0006.tif"][1])
    assert middle["temporal_first"] == 5 and middle["temporal_last"] == 7
    assert middle["phase"] == 6

    # (b) the automatic preprocessing before analysis keeps names from frame 65 on.
    img_dir, img_out = tmp_path / "img_raw", tmp_path / "img_out"
    _write_uint16_series(img_dir, [rng.integers(300, 520, size=(48, 64)) for _ in range(12)], start_num=65)
    result = run_imaging(img_dir, pipe.to_json(), out_dir=img_out)
    assert result.ok
    names = sorted(p.name for p in img_out.glob("*.tif"))
    assert names[0] == "frame_000065.tif" and names[-1] == "frame_000076.tif"
    with tifffile.TiffFile(str(img_out / "frame_000065.tif")) as tif:
        desc = json.loads(tif.pages[0].description)
    assert desc["source_TIFF"] == 65 and desc["source_name"] == "frame_000065.tif"


def test_window_path_without_fixed_encoding_keeps_legacy_names(tmp_path: Path):
    # (c) without fixed 16-bit output the ring-buffer path still writes Img000000.tif...
    rng = np.random.default_rng(12)
    raw_dir, bg_dir = tmp_path / "raw", tmp_path / "bg"
    _write_uint16_series(bg_dir, [rng.integers(560, 640, size=(32, 40)) for _ in range(4)])
    _write_uint16_series(
        raw_dir, [rng.integers(300, 520, size=(32, 40)) for _ in range(6)], prefix="Hyd_", digits=4
    )
    pipe = _window_pipeline(bg_dir, fixed=False)
    out_default, out_explicit = tmp_path / "out_default", tmp_path / "out_explicit"
    res = run_batch(pipe, [BatchTask(name="d", input_path=raw_dir, output_tiff_folder=out_default)], fps=30.0)
    assert res[0].status == "ok", res[0].message
    res = run_batch(
        pipe,
        [BatchTask(name="e", input_path=raw_dir, output_tiff_folder=out_explicit, frame_end_1based=6)],
        fps=30.0,
    )
    assert res[0].status == "ok", res[0].message
    default_files, explicit_files = _read_folder(out_default), _read_folder(out_explicit)
    assert sorted(default_files) == [f"Img{k:06d}.tif" for k in range(6)]
    for name in default_files:
        assert np.array_equal(default_files[name][0], explicit_files[name][0]), name


def test_pipeline_hash_marks_only_window_fixed_combination():
    import hashlib

    from src.core.imaging import pipeline_sha256

    def unmarked(pipe: ProcessingPipeline) -> str:
        text = pipe.to_json()
        canonical = json.dumps(json.loads(text), sort_keys=True, ensure_ascii=False)
        if pipe.requires_composed_sequence():
            canonical += "\nshinari-composed-preprocessing/1"
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    uniform = TemporalAverageStep(n_frames=7, weights="uniform")
    gaussian = TemporalAverageStep(n_frames=7, weights="gaussian", sigma_frames=0.5)
    unchanged = [
        ProcessingPipeline([uniform, BCAdjustStep()]),
        ProcessingPipeline([OpticalDensityStep(), FixedUint16EncodingStep(), BCAdjustStep()]),
        ProcessingPipeline([gaussian, OpticalDensityStep(), FixedUint16EncodingStep(), BCAdjustStep()]),
        ProcessingPipeline([uniform, FixedUint16EncodingStep(enabled=False), BCAdjustStep()]),
    ]
    for pipe in unchanged:
        assert pipeline_sha256(pipe.to_json()) == unmarked(pipe)
    marked = ProcessingPipeline([uniform, OpticalDensityStep(), FixedUint16EncodingStep(), BCAdjustStep()])
    text = marked.to_json()
    canonical = json.dumps(json.loads(text), sort_keys=True, ensure_ascii=False)
    expected = hashlib.sha256((canonical + "\nshinari-window-provenance/1").encode("utf-8")).hexdigest()
    assert pipeline_sha256(text) == expected
    assert pipeline_sha256(text) != unmarked(marked)


# ---------------------------------------------------------------------------
# 1.28.1: dedicated errors for background range, frame range, unset background
# ---------------------------------------------------------------------------

def test_background_and_frame_range_errors_have_kinds(tmp_path: Path):
    from src.preprocess.batch import ERROR_BACKGROUND_RANGE, ERROR_FRAME_RANGE, run_batch_parallel
    from src.preprocess.steps.base import (
        BackgroundImageMissingError,
        BackgroundRangeError,
        FrameRangeError,
    )

    # Constructible without arguments (needed to rebuild them in another process).
    assert BackgroundRangeError().total == 0
    assert FrameRangeError().total == 0
    assert BackgroundImageMissingError().unspecified is False

    rng = np.random.default_rng(5)
    bg_dir, raw_dir = tmp_path / "bg", tmp_path / "raw"
    _write_uint16_series(bg_dir, [rng.integers(500, 600, size=(16, 16)) for _ in range(6)])
    _write_uint16_series(raw_dir, [rng.integers(300, 400, size=(16, 16)) for _ in range(12)])

    od = OpticalDensityStep(bg_path=str(bg_dir), bg_start_1based=1, bg_end_1based=200)
    with pytest.raises(BackgroundRangeError) as bg_err:
        od.background_snapshot(force_reload=True)
    assert (bg_err.value.total, bg_err.value.start, bg_err.value.end) == (6, 1, 200)
    assert isinstance(bg_err.value, ValueError)
    res = run_batch(
        ProcessingPipeline([od]),
        [BatchTask(name="bg", input_path=raw_dir, output_tiff_folder=tmp_path / "out_bg")],
        fps=30.0,
    )
    assert res[0].status == "failed"
    assert res[0].error_kind == ERROR_BACKGROUND_RANGE == "background_range"

    with pytest.raises(FrameRangeError) as fr_err:
        resolve_frame_indices(12, 1, 20)
    assert (fr_err.value.start, fr_err.value.end, fr_err.value.total) == (1, 20, 12)
    plain = ProcessingPipeline([GaussianBlurStep()])
    res = run_batch(
        plain,
        [BatchTask(name="fr", input_path=raw_dir, output_tiff_folder=tmp_path / "out_fr", frame_end_1based=20)],
        fps=30.0,
    )
    assert res[0].status == "failed"
    assert res[0].error_kind == ERROR_FRAME_RANGE == "frame_range"
    parallel = run_batch_parallel(
        plain,
        [
            BatchTask(
                name=f"p{k}", input_path=raw_dir, output_tiff_folder=tmp_path / f"out_p{k}",
                frame_end_1based=20,
            )
            for k in range(2)
        ],
        max_workers=2,
        fps=30.0,
    )
    assert [r.error_kind for r in parallel] == [ERROR_FRAME_RANGE, ERROR_FRAME_RANGE]

    # An empty OD background path is reported as "not set", a wrong path is not.
    with pytest.raises(BackgroundImageMissingError) as unset:
        OpticalDensityStep(bg_path="").background_snapshot(force_reload=True)
    assert unset.value.unspecified is True and unset.value.step_name == "optical_density"
    with pytest.raises(BackgroundImageMissingError) as missing:
        OpticalDensityStep(bg_path=str(tmp_path / "nope")).background_snapshot(force_reload=True)
    assert missing.value.unspecified is False
