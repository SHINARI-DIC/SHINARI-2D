"""Tests for batch image-processing task discovery and execution."""

from __future__ import annotations

import os
import sys
import json
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))



import numpy as np
import pytest
import tifffile

from src.preprocess import batch as batch_module
from src.preprocess.batch import (
    ERROR_MEASUREMENT_ROI_OUTSIDE_IMAGE,
    BatchTask,
    discover_from_paths,
    discover_three_level_tasks,
    discover_subfolders_with_tifs,
    run_batch,
    run_batch_parallel,
)
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.stack_io import ImageStack
from src.preprocess.steps import (
    BCAdjustStep,
    I0CorrectionStep,
    OutlierRemovalStep,
    TemporalAverageStep,
)


# ============================================================
# Test data generation
# ============================================================



@pytest.fixture(autouse=True)
def _restore_process_runtime_settings():
    """Restore settings changed by worker helpers and CLI signal registration."""
    import cv2
    import os
    import signal
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    threads = cv2.getNumThreads()
    interrupt_handler = signal.getsignal(signal.SIGINT)
    try:
        yield
    finally:
        cv2.setNumThreads(threads)
        signal.signal(signal.SIGINT, interrupt_handler)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

def _make_three_level_layout(
    root: Path,
    groups=("group_a",),
    series=("series_a", "series_b"),
    *,
    n_frames: int = 3,
    h: int = 6,
    w: int = 6,
    fill: float = 4.0,
) -> Path:
    """Build ``{root}/{group}/{series}/tif/Img%06d.tif`` and a background image."""
    bg_path = root / "background.tif"
    tifffile.imwrite(str(bg_path), np.full((h, w), 2.0, dtype=np.float32))
    for group in groups:
        for series_name in series:
            seq_dir = root / group / series_name / "tif"
            seq_dir.mkdir(parents=True, exist_ok=True)
            for i in range(n_frames):
                tifffile.imwrite(
                    str(seq_dir / f"Img{i:06d}.tif"),
                    np.full((h, w), fill, dtype=np.float32),
                )
    return bg_path


def _make_pipeline(bg_path: Path) -> ProcessingPipeline:
    return ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
            OutlierRemovalStep(radius=1, threshold=1.0, which="Bright"),
            BCAdjustStep(
                roi_x=0, roi_y=0, roi_width=4, roi_height=4, ref_slice=0
            ),
        ]
    )


# ============================================================
# Discover
# ============================================================

def test_discover_three_level_layout(tmp_path: Path) -> None:
    _make_three_level_layout(
        tmp_path, groups=("group_a",), series=("series_a", "series_b")
    )
    # Noise: create a series folder without a tif subfolder
    (tmp_path / "group_a" / "no_tif_subdir").mkdir()

    tasks = discover_three_level_tasks(tmp_path)
    names = sorted(t.name for t in tasks)
    assert names == ["group_a/series_a", "group_a/series_b"]
    # By default, output goes directly under each series folder
    for t in tasks:
        assert t.output_tiff.parent == t.input_path.parent
        assert t.output_avi.parent == t.input_path.parent
        assert t.output_tiff.name.endswith("_edited_tif.tif")
        assert t.output_avi.name.endswith("_edited.avi")


def test_discover_with_external_tiff_dir(tmp_path: Path) -> None:
    _make_three_level_layout(tmp_path)
    external = tmp_path / "Edited_tif_external"
    tasks = discover_three_level_tasks(
        tmp_path, output_tiff_dir=external, group_dirs=("group_a",)
    )
    for t in tasks:
        assert t.output_tiff.parent == external


def test_discover_filter_by_series_name(tmp_path: Path) -> None:
    _make_three_level_layout(
        tmp_path, series=("series_a", "series_b", "calibration")
    )
    tasks = discover_three_level_tasks(tmp_path, series_filter="series_")
    names = sorted(t.name for t in tasks)
    assert names == ["group_a/series_a", "group_a/series_b"]


def test_discover_simple_paths(tmp_path: Path) -> None:
    bg_path = _make_three_level_layout(tmp_path, series=("series_a",))
    seq_dir = tmp_path / "group_a" / "series_a" / "tif"
    out_dir = tmp_path / "out"
    tasks = discover_from_paths([seq_dir], out_dir)
    assert len(tasks) == 1
    assert tasks[0].input_path == seq_dir
    # A generic folder name like "tif/" is replaced with the parent folder name
    assert tasks[0].output_tiff == out_dir / "series_a_edited_tif.tif"
    assert bg_path.exists()  # The background file still exists


# ============================================================
# Run batch
# ============================================================

def test_run_batch_writes_outputs(tmp_path: Path) -> None:
    bg_path = _make_three_level_layout(tmp_path)
    pipeline = _make_pipeline(bg_path)
    tasks = discover_three_level_tasks(tmp_path, group_dirs=("group_a",))
    assert len(tasks) == 2

    results = run_batch(pipeline, tasks, overwrite=True)
    assert all(r.status == "ok" for r in results), [r.message for r in results]
    for r in results:
        assert r.task.output_tiff.exists()
        assert r.task.output_avi.exists()
        assert r.n_frames_written == 3
        assert r.bc_min is not None and r.bc_max is not None


def test_batch_tiff_outputs_embed_streaming_display_range(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    base = np.arange(36, dtype=np.float32).reshape(6, 6)
    for index in range(3):
        tifffile.imwrite(str(source / f"Img{index:06d}.tif"), base + index)
    stack_path = tmp_path / "result.tif"
    folder_path = tmp_path / "result_folder"
    task = BatchTask(
        name="range-metadata",
        input_path=source,
        output_tiff=stack_path,
        output_tiff_folder=folder_path,
    )
    pipeline = ProcessingPipeline(steps=[
        BCAdjustStep(roi_x=0, roi_y=0, roi_width=6, roi_height=6, ref_slice=0),
    ])
    result = run_batch(pipeline, [task], overwrite=True)[0]
    assert result.status == "ok"
    for path in (stack_path, sorted(folder_path.glob("*.tif"))[0]):
        with tifffile.TiffFile(str(path)) as tif:
            metadata = json.loads(tif.pages[0].description)
        assert metadata["shinari_display_min"] == pytest.approx(result.bc_min)
        assert metadata["shinari_display_max"] == pytest.approx(result.bc_max)


def test_batch_review_avi_uses_the_streaming_display_range(
    tmp_path: Path, monkeypatch,
) -> None:
    """Match AVI writer bounds to batch results and TIFF metadata.

    Check serial execution and an in-process call to the parallel worker entry
    using a temporal-average pipeline and a seeded noisy image stack.
    """
    rng = np.random.default_rng(0)
    base = rng.uniform(80.0, 120.0, size=(32, 32)).astype(np.float32)
    frames = np.stack([
        base + rng.normal(0.0, 20.0, size=base.shape).astype(np.float32)
        for _ in range(20)
    ])
    source = tmp_path / "series.tif"
    tifffile.imwrite(str(source), frames)
    pipeline = ProcessingPipeline(
        steps=[TemporalAverageStep(n_frames=9), BCAdjustStep()]
    )
    early = pipeline.measure_bc(ImageStack.from_path(source), {})

    captured: dict = {}
    real_writer = batch_module.AviStackWriter

    class _SpyWriter(real_writer):  # type: ignore[misc, valid-type]
        def __init__(self, path, *args, **kwargs):
            captured["bc_min"] = float(kwargs["bc_min"])
            captured["bc_max"] = float(kwargs["bc_max"])
            super().__init__(path, *args, **kwargs)

    monkeypatch.setattr(batch_module, "AviStackWriter", _SpyWriter)
    task = BatchTask(
        name="series",
        input_path=source,
        output_tiff=tmp_path / "series_edited_tif.tif",
        output_avi=tmp_path / "series_edited.avi",
    )

    result = run_batch(pipeline, [task], overwrite=True, fps=30.0)[0]

    assert result.status == "ok", result.message
    assert result.n_frames_written == 20
    assert task.output_avi.exists()
    assert captured["bc_min"] == pytest.approx(result.bc_min)
    assert captured["bc_max"] == pytest.approx(result.bc_max)
    with tifffile.TiffFile(str(task.output_tiff)) as tif:
        metadata = json.loads(tif.pages[0].description)
    assert metadata["shinari_display_min"] == pytest.approx(captured["bc_min"])
    assert metadata["shinari_display_max"] == pytest.approx(captured["bc_max"])
    # For this stack, the pre-streaming measurement has a wider range.
    early_width = early["bc_max"] - early["bc_min"]
    avi_width = captured["bc_max"] - captured["bc_min"]
    assert early_width > 1.3 * avi_width
    assert captured["bc_min"] != pytest.approx(early["bc_min"])

    # The parallel worker entry runs the same task code; called in-process
    # here so the spy can observe the writer it creates.
    captured.clear()
    r_dict = batch_module._run_one_task_in_subprocess(
        pipeline.to_json(),
        {
            "name": "series",
            "input_path": str(source),
            "output_tiff": str(task.output_tiff),
            "output_avi": str(task.output_avi),
            "output_tiff_folder": None,
            "ref_slice": None,
        },
        True, 30.0, 1,
    )
    assert r_dict["status"] == "ok", r_dict["message"]
    assert captured["bc_min"] == pytest.approx(r_dict["bc_min"])
    assert captured["bc_max"] == pytest.approx(r_dict["bc_max"])


def test_run_batch_skips_when_outputs_exist(tmp_path: Path) -> None:
    bg_path = _make_three_level_layout(tmp_path)
    pipeline = _make_pipeline(bg_path)
    tasks = discover_three_level_tasks(tmp_path, group_dirs=("group_a",))

    # First pass: write outputs
    run_batch(pipeline, tasks, overwrite=True)

    # Second pass: with overwrite=False, it should be skipped
    results = run_batch(pipeline, tasks, overwrite=False)
    assert all(r.status == "skipped" for r in results)


def test_run_batch_overwrite_replaces_outputs(tmp_path: Path) -> None:
    bg_path = _make_three_level_layout(tmp_path)
    pipeline = _make_pipeline(bg_path)
    tasks = discover_three_level_tasks(tmp_path, group_dirs=("group_a",))

    run_batch(pipeline, tasks, overwrite=True)
    out_path = tasks[0].output_tiff
    np.testing.assert_array_equal(tifffile.imread(str(out_path)), 2.0)

    # Change the source so retaining the first output cannot pass.  A newer
    # timestamp alone does not prove that the replacement has new contents.
    for task in tasks:
        for index in range(3):
            tifffile.imwrite(
                str(task.input_path / f"Img{index:06d}.tif"),
                np.full((6, 6), 8.0, dtype=np.float32),
            )
    results = run_batch(pipeline, tasks, overwrite=True)
    assert len(results) == len(tasks) == 2
    assert all(result.status == "ok" for result in results)
    for task in tasks:
        restored = tifffile.imread(str(task.output_tiff))
        assert restored.shape == (3, 6, 6)
        np.testing.assert_array_equal(restored, 4.0)  # 8.0 / background 2.0


def test_run_batch_cancel_stops_remaining(tmp_path: Path) -> None:
    bg_path = _make_three_level_layout(
        tmp_path, series=("series_a", "series_b", "series_c", "series_d")
    )
    pipeline = _make_pipeline(bg_path)
    tasks = discover_three_level_tasks(tmp_path, group_dirs=("group_a",))
    assert len(tasks) == 4

    state = {"done": 0}

    def on_task_done(_r):
        state["done"] += 1

    def cancel():
        # Cancel after 1 task completes
        return state["done"] >= 1

    results = run_batch(
        pipeline, tasks, overwrite=True,
        cancel=cancel, on_task_done=on_task_done,
    )
    statuses = [r.status for r in results]
    assert statuses[0] == "ok"
    # cancel() returns True after 1 task completes -> no further tasks become ok
    assert sum(1 for s in statuses if s == "ok") == 1
    assert "cancelled" in statuses


def test_run_batch_progress_callbacks(tmp_path: Path) -> None:
    bg_path = _make_three_level_layout(tmp_path)
    pipeline = _make_pipeline(bg_path)
    tasks = discover_three_level_tasks(tmp_path, group_dirs=("group_a",))

    overall: list[tuple[int, int]] = []
    starts: list[BatchTask] = []
    dones = []
    frames: list[tuple[str, int, int]] = []

    run_batch(
        pipeline, tasks, overwrite=True,
        on_overall_progress=lambda i, n: overall.append((i, n)),
        on_task_start=lambda t: starts.append(t),
        on_task_done=lambda r: dones.append(r),
        on_frame_progress=lambda t, i, n: frames.append((t.name, i, n)),
    )
    assert len(starts) == len(tasks)
    assert len(dones) == len(tasks)
    # The frame callback should fire n_frames times per task
    counts = {}
    for name, _i, _n in frames:
        counts[name] = counts.get(name, 0) + 1
    assert all(c == 3 for c in counts.values())
    # The final overall entry is (total, total)
    assert overall[-1] == (len(tasks), len(tasks))


def test_run_batch_phase_progress_callback(tmp_path: Path) -> None:
    """Report sampling progress for fixed-pattern measurement before frame writes."""
    from src.preprocess.steps import FixedPatternRemovalStep

    bg_path = _make_three_level_layout(
        tmp_path, series=("series_a",), n_frames=6,
    )
    pipeline = ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
            FixedPatternRemovalStep(
                roi_x=0, roi_y=0, roi_width=3, roi_height=3,
                mode="subtract", n_sample_frames=4,
            ),
            BCAdjustStep(roi_x=0, roi_y=0, roi_width=4, roi_height=4, ref_slice=0),
        ]
    )
    tasks = discover_three_level_tasks(tmp_path, group_dirs=("group_a",))
    assert len(tasks) == 1

    phases: list[tuple[str, str, int, int]] = []
    results = run_batch(
        pipeline, tasks, overwrite=True,
        on_phase_progress=lambda t, phase, cur, total: phases.append(
            (t.name, phase, cur, total)
        ),
    )
    assert results[0].status == "ok"
    assert phases, "on_phase_progress was never called"
    assert all(p[1] == "fixed_pattern" for p in phases)
    assert all(p[0] == tasks[0].name for p in phases)
    assert [p[2] for p in phases] == list(range(1, 5))  # 1..4 in order


def test_run_batch_partial_outputs(tmp_path: Path) -> None:
    """Disabling AVI output leaves no AVI path and permits TIFF processing."""
    bg_path = _make_three_level_layout(tmp_path)
    pipeline = _make_pipeline(bg_path)
    tasks = discover_three_level_tasks(
        tmp_path, group_dirs=("group_a",), include_avi=False
    )
    for t in tasks:
        assert t.output_avi is None
    results = run_batch(pipeline, tasks, overwrite=True)
    assert all(r.status == "ok" for r in results)
    for r in results:
        assert r.task.output_tiff.exists()


def test_run_batch_log_file(tmp_path: Path) -> None:
    bg_path = _make_three_level_layout(tmp_path)
    pipeline = _make_pipeline(bg_path)
    tasks = discover_three_level_tasks(tmp_path, group_dirs=("group_a",))
    log_path = tmp_path / "batch.log"
    run_batch(pipeline, tasks, overwrite=True, log_path=log_path)
    text = log_path.read_text(encoding="utf-8")
    assert "Batch start" in text
    assert "Summary:" in text
    for t in tasks:
        assert t.name in text


def test_run_batch_cancel_does_not_leave_partial_outputs(tmp_path: Path) -> None:
    """Check final-path cleanup after cancellation and a successful retry.

    After the retry, check that TIFF and AVI outputs exist and their ``.part``
    paths do not exist.
    """
    bg_path = _make_three_level_layout(
        tmp_path, series=("series_a",), n_frames=5
    )
    pipeline = _make_pipeline(bg_path)
    tasks = discover_three_level_tasks(tmp_path, group_dirs=("group_a",))
    assert len(tasks) == 1

    # Interrupt when the cancellation callback is polled for the third time.
    counter = {"n": 0}

    def cancel():
        counter["n"] += 1
        # The first two polls return False; subsequent polls return True.
        return counter["n"] > 2

    results = run_batch(pipeline, tasks, overwrite=True, cancel=cancel)
    assert results[0].status == "cancelled"

    # No partial file should remain at the final output path
    assert not tasks[0].output_tiff.exists(), (
        f"Cancelled run leaked a partial TIFF at {tasks[0].output_tiff}"
    )
    assert not tasks[0].output_avi.exists(), (
        f"Cancelled run leaked a partial AVI at {tasks[0].output_avi}"
    )

    # Run a second pass with overwrite=False -> should complete as ok, not skipped
    results2 = run_batch(pipeline, tasks, overwrite=False)
    assert results2[0].status == "ok", (
        f"Re-run after cancel should succeed, got: {results2[0].status} "
        f"({results2[0].message})"
    )
    assert tasks[0].output_tiff.exists()
    assert tasks[0].output_avi.exists()
    # No transaction workspace should remain.
    assert not list(tmp_path.rglob(".shinari-output-transaction-*"))
    assert not (tasks[0].output_tiff.parent /
                (tasks[0].output_tiff.name + ".part")).exists()
    assert not (tasks[0].output_avi.parent /
                (tasks[0].output_avi.name + ".part")).exists()


def test_run_batch_failure_does_not_leave_partial_outputs(tmp_path: Path) -> None:
    """An out-of-bounds ROI leaves no final TIFF/AVI or TIFF ``.part`` file."""
    bg_path = _make_three_level_layout(tmp_path, series=("series_a",))
    bad_pipeline = ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
            BCAdjustStep(roi_x=0, roi_y=0, roi_width=999, roi_height=999, ref_slice=0),
        ]
    )
    tasks = discover_three_level_tasks(tmp_path, group_dirs=("group_a",))
    results = run_batch(bad_pipeline, tasks, overwrite=True)
    assert results[0].status == "failed"
    assert not tasks[0].output_tiff.exists()
    assert not tasks[0].output_avi.exists()
    # No transaction workspace remains either.
    assert not list(tmp_path.rglob(".shinari-output-transaction-*"))
    assert not (tasks[0].output_tiff.parent /
                (tasks[0].output_tiff.name + ".part")).exists()


# ============================================================
# discover_from_paths naming
# ============================================================

def test_discover_from_paths_uses_parent_name_for_tif_subdir(tmp_path: Path) -> None:
    """Use parent series names to distinguish inputs ending in ``tif/``."""
    for series_name in ("series_a", "series_b"):
        d = tmp_path / series_name / "tif"
        d.mkdir(parents=True)
        tifffile.imwrite(
            str(d / "Img000000.tif"),
            np.ones((4, 4), dtype=np.float32),
        )
    paths = [tmp_path / "series_a" / "tif", tmp_path / "series_b" / "tif"]
    out = tmp_path / "out"
    tasks = discover_from_paths(paths, out)
    names = sorted(t.name for t in tasks)
    assert names == ["series_a", "series_b"]
    tiff_outs = [t.output_tiff for t in tasks]
    assert len(set(tiff_outs)) == len(tiff_outs)


def test_discover_from_paths_collision_raises(tmp_path: Path) -> None:
    """A collision that even the parent folder name cannot disambiguate raises
    ValueError explicitly."""
    a = tmp_path / "set_a" / "series"
    b = tmp_path / "set_b" / "series"
    for d in (a, b):
        d.mkdir(parents=True)
        tifffile.imwrite(
            str(d / "img.tif"),
            np.ones((4, 4), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="collision"):
        discover_from_paths([a, b], tmp_path / "out")


def test_discover_subfolders_with_tifs_basic(tmp_path: Path) -> None:
    """Simple-mode discovery for parent/sub_tif/."""
    # Layout: two specimen TIFF folders and one empty non-TIFF folder.
    parent = tmp_path / "parent"
    parent.mkdir()
    for name in ("specimen_A_tif", "specimen_B_tif"):
        d = parent / name
        d.mkdir()
        tifffile.imwrite(
            str(d / "Img000000.tif"), np.ones((4, 4), dtype=np.float32)
        )
    # Non-TIF folder is ignored
    (parent / "non_tif_folder").mkdir()
    out = tmp_path / "out"
    tasks = discover_subfolders_with_tifs(
        parent, out,
        include_tiff=False, include_avi=False, include_tiff_folder=True,
    )
    names = sorted(t.name for t in tasks)
    assert names == ["specimen_A_tif", "specimen_B_tif"]
    # Output tiff_folder paths are populated
    for t in tasks:
        assert t.output_tiff_folder is not None
        assert t.output_tiff_folder.parent == out
        assert t.output_tiff_folder.name.endswith("_processed")
    # No tiff / avi outputs since they're disabled
    assert all(t.output_tiff is None for t in tasks)
    assert all(t.output_avi is None for t in tasks)


def test_discover_subfolders_with_tifs_name_filter(tmp_path: Path) -> None:
    """Only subfolders that partially match name_filter are picked up."""
    parent = tmp_path / "p"
    parent.mkdir()
    for name in ("specimen_A_tif", "specimen_B_tif", "calibration"):
        d = parent / name
        d.mkdir()
        tifffile.imwrite(str(d / "Img.tif"), np.ones((4, 4), dtype=np.float32))
    tasks = discover_subfolders_with_tifs(
        parent, tmp_path / "out", name_filter="_tif",
        include_tiff_folder=True,
    )
    assert sorted(t.name for t in tasks) == ["specimen_A_tif", "specimen_B_tif"]


def test_discover_subfolders_with_tifs_requires_an_output_mode(tmp_path: Path) -> None:
    """With every output type disabled, the error names the arguments to set."""
    parent = tmp_path / "p"
    (parent / "s1").mkdir(parents=True)
    tifffile.imwrite(str(parent / "s1" / "Img.tif"), np.ones((4, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="At least one of include_tiff"):
        discover_subfolders_with_tifs(
            parent, tmp_path / "out",
            include_tiff=False, include_avi=False, include_tiff_folder=False,
        )


def test_discover_subfolders_with_tifs_recursive(tmp_path: Path) -> None:
    """recursive=True also picks up deeply nested folders."""
    parent = tmp_path / "p"
    (parent / "a" / "b" / "deep_tif").mkdir(parents=True)
    tifffile.imwrite(
        str(parent / "a" / "b" / "deep_tif" / "Img.tif"),
        np.ones((4, 4), dtype=np.float32),
    )
    tasks = discover_subfolders_with_tifs(
        parent, tmp_path / "out", recursive=True,
        include_tiff_folder=True,
    )
    assert len(tasks) == 1
    # Stem reflects depth
    assert "deep_tif" in tasks[0].name


def test_run_batch_tiff_folder_output(tmp_path: Path) -> None:
    """Batch processing runs to completion in TIFF-folder output mode."""
    # Build a tiny stack folder
    bg_path = tmp_path / "bg.tif"
    tifffile.imwrite(str(bg_path), np.full((6, 6), 2.0, dtype=np.float32))
    in_folder = tmp_path / "input_tif"
    in_folder.mkdir()
    for i in range(3):
        tifffile.imwrite(
            str(in_folder / f"Img{i:06d}.tif"),
            np.full((6, 6), 4.0, dtype=np.float32),
        )
    pipeline = ProcessingPipeline(steps=[
        I0CorrectionStep(bg_path=str(bg_path)),
    ])
    out_dir = tmp_path / "results"
    task = BatchTask(
        name="input_tif",
        input_path=in_folder,
        output_tiff_folder=out_dir / "input_tif_processed",
    )
    results = run_batch(pipeline, [task], overwrite=True)
    assert len(results) == 1
    assert results[0].status == "ok"
    out_folder = out_dir / "input_tif_processed"
    assert out_folder.is_dir()
    files = sorted(out_folder.glob("Img*.tif"))
    assert len(files) == 3
    # The value is 4.0 / 2.0 = 2.0
    arr = tifffile.imread(str(files[0]))
    assert arr.dtype == np.float32
    np.testing.assert_allclose(arr, 2.0)


def test_run_batch_parallel_succeeds_with_one_worker(tmp_path: Path) -> None:
    """A TIFF-only task returns one successful result with ``max_workers=1``."""
    bg_path = _make_three_level_layout(tmp_path, series=("series_a",))
    pipeline = ProcessingPipeline(steps=[
        I0CorrectionStep(bg_path=str(bg_path)),
    ])
    # AVI output requires BCAdjustStep, so use a TIFF-only task
    tasks = discover_three_level_tasks(
        tmp_path, group_dirs=("group_a",), include_avi=False,
    )
    results = run_batch_parallel(
        pipeline, tasks, max_workers=1, overwrite=True,
    )
    assert len(results) == 1
    assert results[0].status == "ok", f"Expected ok, got: {results[0].message}"


def test_batch_dialog_preset_switch(tmp_path: Path) -> None:
    """A different preset can be loaded from the Batch dialog.

    Loading via a file replaces self.pipeline; syncing with the GUI restores
    the original pipeline.
    """
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QGroupBox
    app = QApplication.instance() or QApplication([])
    from src.gui.preprocess.batch_dialog import BatchDialog
    from src.preprocess.steps import I0CorrectionStep, OutlierRemovalStep

    # Initial GUI pipeline = I0 only
    initial = ProcessingPipeline(steps=[I0CorrectionStep(bg_path="/init")])
    dlg = BatchDialog(initial)
    assert dlg.pipeline is initial
    titles = {box.title() for box in dlg.findChildren(QGroupBox)}
    assert {
        "使用する設定",
        "入力",
        "フォルダ絞り込み（任意）",
        "出力先と形式",
        "適用する画像処理",
    } <= titles
    assert not [
        title for title in titles
        if title.startswith(("0. ", "1. ", "2. ", "3. ", "4. "))
    ]

    # Prepare a different preset as JSON
    other = ProcessingPipeline(steps=[
        I0CorrectionStep(bg_path="/other"),
        OutlierRemovalStep(radius=3),
    ])
    other_path = tmp_path / "other.json"
    other_path.write_text(other.to_json(), encoding="utf-8")

    # Manually assign deserialized settings to test view refresh and GUI sync.
    # This case does not exercise the preset-loading action.
    from src.preprocess.pipeline import ProcessingPipeline as _P
    text = other_path.read_text(encoding="utf-8")
    dlg.pipeline = _P.from_json(text)
    dlg._current_preset_label = f"設定ファイル: {other_path}"
    dlg._refresh_pipeline_view()
    assert len(dlg.pipeline) == 2
    assert dlg._current_preset_label.startswith("設定ファイル:")

    # Sync with the GUI
    dlg._on_sync_with_gui()
    assert dlg.pipeline is initial
    assert dlg._current_preset_label == "メイン画面の現在の設定"

    dlg.close()


def test_run_batch_parallel_worker_pickle_round_trip() -> None:
    """The worker function survives a pickle round trip as a callable."""
    import pickle
    from src.preprocess.batch import _run_one_task_in_subprocess
    data = pickle.dumps(_run_one_task_in_subprocess)
    assert len(data) > 0
    fn = pickle.loads(data)
    assert callable(fn)


def test_run_batch_parallel_real_2_workers(tmp_path: Path) -> None:
    """A two-worker process pool returns two successful task results and callbacks."""
    bg_path = _make_three_level_layout(
        tmp_path, series=("series_a", "series_b"),
    )
    pipeline = ProcessingPipeline(steps=[
        I0CorrectionStep(bg_path=str(bg_path)),
    ])
    tasks = discover_three_level_tasks(
        tmp_path, group_dirs=("group_a",), include_avi=False,
    )
    assert len(tasks) == 2

    completed = []
    def on_done(r):
        completed.append((r.task.name, r.status))

    results = run_batch_parallel(
        pipeline, tasks,
        max_workers=2,
        overwrite=True,
        on_task_done=on_done,
    )
    assert len(results) == 2
    statuses = [r.status for r in results]
    assert all(s == "ok" for s in statuses), f"Statuses: {statuses}"
    assert len(completed) == 2


def test_compute_cv2_threads_request_bound() -> None:
    """Bound requested OpenCV threads by the larger core or worker count."""
    from src.preprocess.batch import _compute_cv2_threads
    from src.preprocess.hardware import detect_cached

    phys = detect_cached().physical_cores
    for n_workers in (1, 2, 4, 8, max(1, phys)):
        cvt = _compute_cv2_threads(n_workers)
        assert cvt >= 1
        # Each worker requests at least one thread, even when workers exceed cores.
        assert cvt * n_workers <= max(phys, n_workers)


def test_run_batch_parallel_bit_exact_with_serial(tmp_path: Path) -> None:
    """TIFF pixels match between serial and parallel I0 correction for two tasks."""
    bg_path = _make_three_level_layout(
        tmp_path, series=("series_a", "series_b"),
    )
    pipeline = ProcessingPipeline(steps=[I0CorrectionStep(bg_path=str(bg_path))])

    # Serial
    tasks_serial = discover_three_level_tasks(
        tmp_path, group_dirs=("group_a",), include_avi=False,
        output_tiff_dir=tmp_path / "serial-output",
    )
    expected_names = {"group_a/series_a", "group_a/series_b"}
    assert {task.name for task in tasks_serial} == expected_names
    serial_results = run_batch(pipeline, tasks_serial, overwrite=True)
    assert len(serial_results) == len(expected_names)
    assert {result.task.name for result in serial_results} == expected_names
    assert all(result.status == "ok" for result in serial_results)
    serial_out = {
        t.name: tifffile.imread(str(t.output_tiff))
        for t in tasks_serial if t.output_tiff
    }

    # Independent empty destinations prevent a no-op from reusing serial files.
    tasks_par = discover_three_level_tasks(
        tmp_path, group_dirs=("group_a",), include_avi=False,
        output_tiff_dir=tmp_path / "parallel-output",
    )
    assert {task.name for task in tasks_par} == expected_names
    assert all(task.output_tiff is not None for task in tasks_par)
    assert all(not task.output_tiff.exists() for task in tasks_par)
    parallel_results = run_batch_parallel(
        pipeline, tasks_par, max_workers=2, overwrite=True,
    )
    assert len(parallel_results) == len(expected_names)
    assert {result.task.name for result in parallel_results} == expected_names
    assert all(result.status == "ok" for result in parallel_results)
    for t in tasks_par:
        par = tifffile.imread(str(t.output_tiff))
        np.testing.assert_array_equal(par, serial_out[t.name])


def test_run_batch_failure_recorded(tmp_path: Path) -> None:
    """Both tasks report an out-of-bounds measurement ROI as failed."""
    bg_path = _make_three_level_layout(
        tmp_path, series=("series_a", "series_b")
    )
    # Both tasks use the same pipeline with an out-of-bounds ROI.
    bad_pipeline = ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
            BCAdjustStep(roi_x=0, roi_y=0, roi_width=999, roi_height=999, ref_slice=0),
        ]
    )
    tasks = discover_three_level_tasks(tmp_path, group_dirs=("group_a",))
    results = run_batch(bad_pipeline, tasks, overwrite=True)
    assert len(results) == 2
    assert all(r.status == "failed" for r in results)
    assert all("ROI extends beyond the image" in r.message for r in results)
    assert all(r.error_kind == ERROR_MEASUREMENT_ROI_OUTSIDE_IMAGE for r in results)


def test_parallel_cancellation_collects_saved_task_results(tmp_path: Path) -> None:
    """Cancellation retains real worker outcomes and their completion notices."""
    bg_path = _make_three_level_layout(
        tmp_path, series=("series_a", "series_b", "series_c", "series_d"),
    )
    pipeline = ProcessingPipeline(steps=[I0CorrectionStep(bg_path=str(bg_path))])
    tasks = discover_three_level_tasks(
        tmp_path, group_dirs=("group_a",), include_avi=False,
    )
    started = []
    completed = []
    results = run_batch_parallel(
        pipeline, tasks, max_workers=2, overwrite=True,
        cancel=lambda: len(started) == len(tasks),
        on_task_start=lambda task: started.append(task.name),
        on_task_done=lambda result: completed.append(result.task.name),
    )
    saved = {task.name for task in tasks if task.output_tiff.exists()}
    assert saved, "At least the first completed worker must have saved output"
    assert {result.task.name for result in results} == saved
    assert set(completed) == saved
    assert len(completed) == len(results)
    assert all(result.status == "ok" and result.n_frames_written == 3
               for result in results)
