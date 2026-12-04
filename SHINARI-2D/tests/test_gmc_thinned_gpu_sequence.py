"""Thinned images with image tracking through the GPU branches of both analysis entries.

The images are made here. A random speckle field moves 2 px to the right in
each source image, so image n has the true displacement u = 2n px, v = 0.
Every 30th image is analysed. Image 30 has moved 60 px and image 60 has moved
120 px, both far beyond the 8 px search range, so only the image-by-image
tracking prepared before DIC (global motion compensation) can place their
search windows.

CUDA is not used. The GPU engine factory returns the product's CPU engine, so
these tests check what the host passes into the GPU branch and its CPU retry
(prepared search positions, target order, restart from the first target), not
GPU arithmetic. Each case must give 12 finite points within 0.05 px of the
truth at every analysed time.
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np
import pytest

from src.core import gpu_execution, parallel_batch
from src.core.dic_engine import DICEngine, DICParameters
from src.core.io_handler import ImageLoader
from src.core.reference_builder import ReferenceFrameConfig
from src.gui import batch_panel as bp


SHIFT_PX = 2                 # true x motion per source image
COUNT = 61                   # source images 0..60
STRIDE = 30                  # analysed images 0, 30 and 60
SHAPE = (256, 800)           # height, width
ROI = (220, 60, 160, 140)    # x, y, width, height: 4 x 3 = 12 points
POINTS = 12
TOLERANCE_PX = 0.05


def _digest(image):
    pixels = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    return hashlib.sha256(pixels.tobytes()).hexdigest()


@pytest.fixture(scope="module")
def moving_images(tmp_path_factory):
    """Write the 61 source images once and map their pixels to image numbers."""
    folder = tmp_path_factory.mktemp("gmc_thinned")
    rng = np.random.default_rng(202610257)
    width = SHAPE[1] + SHIFT_PX * (COUNT - 1) + 40
    field = cv2.GaussianBlur(
        rng.integers(20, 236, (SHAPE[0], width), np.uint8), (0, 0), .85)
    base = SHIFT_PX * (COUNT - 1) + 20
    index_of = {}
    for index in range(COUNT):
        left = base - SHIFT_PX * index      # content moves +SHIFT_PX in x
        frame = np.ascontiguousarray(field[:, left:left + SHAPE[1]])
        assert cv2.imwrite(str(folder / f"{index:03}.png"), frame,
                           [cv2.IMWRITE_PNG_COMPRESSION, 1])
        index_of[_digest(frame)] = index
    assert len(index_of) == COUNT
    return folder, index_of


def _params(mode, reference):
    return DICParameters(
        subset_size=31, step_size=40, search_range=8, n_workers=1,
        subpixel_method="icgn", icgn_interp="bspline5", icgn_fallback="nan",
        global_motion_comp=True,
        update_reference=reference == "sequential",
        adaptive_reference=reference == "adaptive",
        extra={"intensity_mode": "native",
               "gpu_execution": {"schema_version": 1, "mode": mode,
                                 "auto_min_point_frames": 0}},
    )


def _budget():
    return {"cpu_budget": 1, "concurrent_jobs": 1, "frame_workers": 1,
            "subset_threads": 1, "memory_budget_bytes": 512 * 1024**2}


def _install_gpu_stand_in(monkeypatch, index_of, *, fail_gpu_at=None):
    """Report a ready GPU and let a CPU engine stand in for the GPU engine.

    Every DIC call is recorded as (device, image number). ``fail_gpu_at``
    raises on that GPU call, as a GPU failing in the middle of a sequence.
    """
    calls, metas = [], []

    def plan(params, _reference, _roi, count, **_kwargs):
        return gpu_execution.GPUExecutionPlan(
            requested_mode=gpu_execution.get_mode(params), backend="gpu",
            reason="stub GPU", reason_code="gpu_preflight_ready",
            frame_count=int(count),
            fused_threads=gpu_execution._fused_threads(params),
            runtime_python="stub-python",
        )

    def gpu_engine(params, _count, **_kwargs):
        engine = DICEngine(gpu_execution._cpu_parameters(params))
        engine._test_device = "gpu"
        return engine

    real_process = DICEngine.process_frame

    def process_frame(engine, image, **kwargs):
        device = getattr(engine, "_test_device", "cpu")
        calls.append((device, index_of.get(_digest(image))))
        if (device == "gpu" and fail_gpu_at is not None
                and sum(name == "gpu" for name, _ in calls) == fail_gpu_at):
            raise RuntimeError("injected GPU failure")
        return real_process(engine, image, **kwargs)

    real_execute = gpu_execution.execute_frame_sequence

    def execute(*args, **kwargs):
        kwargs["gpu_engine_factory"] = gpu_engine
        outcome = real_execute(*args, **kwargs)
        metas.append(dict(outcome.execution_meta))
        return outcome

    monkeypatch.setattr(gpu_execution, "plan_gpu_execution", plan)
    # The stand-in engine is the CPU sampler itself.
    monkeypatch.setattr(gpu_execution, "_icgn_sampling_matches", lambda _interp: True)
    monkeypatch.setattr(gpu_execution, "execute_frame_sequence", execute)
    monkeypatch.setattr(DICEngine, "process_frame", process_frame)
    # Keep CPU retries in this process on every PC.
    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_a, **_k: False)
    monkeypatch.setattr(bp, "_batch_cpu_budget", lambda *_a, **_k: _budget())
    return calls, metas


def _reference_config(reference):
    # A custom reference built from the first selected image; that image is
    # analysed too.
    return ReferenceFrameConfig(enabled=True, n_frames=1) if reference == "custom" else None


def _run_single(app, folder, params, reference):
    from src.gui.app_window import AnalysisThread

    loader = ImageLoader.from_folder(str(folder), start=0, end=COUNT, step=STRIDE)
    worker = AnalysisThread(loader, params, roi=ROI,
                            ref_config=_reference_config(reference))
    errors, done = [], []
    worker.error.connect(errors.append)
    worker.analysis_done.connect(done.append)
    try:
        worker.run()
        results = list(worker.results)
        first = int(worker.results_first_rel_idx)
    finally:
        loader.close()
        worker.deleteLater()
        app.processEvents()
    assert errors == []
    assert done == [True]
    return results, first


def _run_batch(app, folder, params, reference, out_dir, monkeypatch):
    job = bp.BatchJob(folder, fps=20., start_frame=0, end_frame=COUNT, step=STRIDE,
                      n_source_frames=COUNT)
    worker = bp.BatchAnalysisThread(
        [job], params, out_dir, export_strain=False, export_displacement=False,
        ref_config=_reference_config(reference), max_workers=1, roi=ROI,
    )
    saved, errors, finished = [], [], []
    real_save = bp.ProjectFile.save

    def save(*args, **kwargs):
        saved.append(list(kwargs["results"]))
        return real_save(*args, **kwargs)

    monkeypatch.setattr(bp.ProjectFile, "save", save)
    worker.job_error.connect(lambda _index, message: errors.append(message))
    worker.all_finished.connect(lambda ok, total: finished.append((ok, total)))
    try:
        worker.run()
    finally:
        worker.deleteLater()
        app.processEvents()
    assert errors == []
    assert finished == [(1, 1)]
    assert len(saved) == 1
    return saved[0], (0 if reference == "custom" else 1)


def _scores(results, first):
    rows = []
    for offset, result in enumerate(results):
        image = (first + offset) * STRIDE
        values = np.asarray(result.displacements, dtype=np.float64).reshape(-1, 2)
        error = np.hypot(values[:, 0] - SHIFT_PX * image, values[:, 1])
        finite = np.isfinite(error)
        rows.append({"image": image, "points": int(error.size),
                     "finite": int(finite.sum()),
                     "within": int((finite & (error <= TOLERANCE_PX)).sum())})
    return rows


def _check_case(app, tmp_path, monkeypatch, moving_images, *, entry, reference, device):
    folder, index_of = moving_images
    retry = device == "auto_gpu_fails_second"
    calls, metas = _install_gpu_stand_in(
        monkeypatch, index_of, fail_gpu_at=2 if retry else None)
    params = _params("auto" if retry else "required", reference)
    if entry == "single":
        results, first = _run_single(app, folder, params, reference)
    else:
        results, first = _run_batch(app, folder, params, reference,
                                    tmp_path / "batch_out", monkeypatch)

    images = list(range(0 if reference == "custom" else STRIDE, COUNT, STRIDE))
    assert first * STRIDE == images[0]
    scores = _scores(results, first)
    expected = [{"image": image, "points": POINTS, "finite": POINTS, "within": POINTS}
                for image in images]
    assert scores == expected, (
        f"points within {TOLERANCE_PX} px of u = {SHIFT_PX} x image number, v = 0")

    assert len(metas) == 1, "the analysis did not go through the GPU execution layer"
    meta = metas[0]
    if retry:
        assert meta["actual_backend"] == "cpu"
        assert meta["cpu_fallback"] is True
        assert meta["discarded_gpu_frames"] == 1
        assert calls == [("gpu", image) for image in images[:2]] + [
            ("cpu", image) for image in images]
    else:
        assert meta["actual_backend"] == "gpu"
        assert meta["cpu_fallback"] is False
        assert calls == [("gpu", image) for image in images]


@pytest.mark.parametrize("device", ["required", "auto_gpu_fails_second"])
@pytest.mark.parametrize("reference", ["fixed", "sequential"])
@pytest.mark.parametrize("entry", ["single", "batch"])
def test_thinned_gmc_matches_truth_through_gpu_branch_and_cpu_retry(
    app, tmp_path, monkeypatch, moving_images, entry, reference, device,
):
    _check_case(app, tmp_path, monkeypatch, moving_images,
                entry=entry, reference=reference, device=device)


@pytest.mark.parametrize(("entry", "reference"), [("single", "adaptive"), ("batch", "custom")])
def test_thinned_gmc_matches_truth_with_adaptive_or_custom_reference_on_gpu(
    app, tmp_path, monkeypatch, moving_images, entry, reference,
):
    _check_case(app, tmp_path, monkeypatch, moving_images,
                entry=entry, reference=reference, device="required")
