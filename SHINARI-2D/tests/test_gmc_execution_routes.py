"""Image-tracked search positions through real CPU, GUI and saved-project routes."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.core import hardware, parallel_batch
from src.core.dic_engine import DICParameters
from src.core.io_handler import ImageLoader, ProjectFile


ROI = (45, 40, 100, 90)


@pytest.fixture
def source(tmp_path):
    rng = np.random.default_rng(71020)
    ref = cv2.GaussianBlur(rng.integers(0, 256, (180, 300), np.uint8), (5, 5), 0.9)
    folder = tmp_path / "images"
    folder.mkdir()
    for index in range(17):
        frame = cv2.warpAffine(ref, np.float32([[1, 0, 3 * index], [0, 1, 0]]),
                               (300, 180), flags=cv2.INTER_CUBIC)
        assert cv2.imwrite(str(folder / f"{index:03}.png"), frame)
    return folder


def params():
    return DICParameters(subset_size=21, step_size=20, search_range=5,
                         global_motion_comp=True, n_workers=1)


def equal_results(left, right):
    assert len(left) == len(right) == 4
    for actual, expected in zip(left, right):
        for key in ("displacements", "correlation", "exx", "eyy", "exy"):
            np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))


@pytest.mark.parametrize("route", ["sequential", "parallel", "pool_retry"])
def test_analysis_thread_tracks_skipped_images_and_roundtrips(app, source, monkeypatch, tmp_path, route):
    from src.gui.app_window import AnalysisThread
    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_a, **_k: route != "sequential")
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    monkeypatch.setenv("SHINARI_FRAME_WORKERS", "2")
    real_iterator = parallel_batch.iter_chunk_results

    def controlled_pool(*args, **kwargs):
        if route == "pool_retry":
            raise RuntimeError("test process startup failure")
        kwargs.update(n_procs=2, chunk=1)
        return real_iterator(*args, **kwargs)

    monkeypatch.setattr(parallel_batch, "iter_chunk_results", controlled_pool)
    loader = ImageLoader.from_folder(str(source), start=0, end=17, step=4)
    thread = AnalysisThread(loader, params(), roi=ROI)
    errors, done = [], []
    thread.error.connect(errors.append)
    thread.analysis_done.connect(done.append)
    thread.run()
    assert errors == []
    assert done == [True]
    assert len(thread.results) == 4
    if route == "parallel":
        assert thread.cpu_parallel_plan["mode"] == "process"
        assert thread.cpu_parallel_plan["planned_workers"] == 2
    elif route == "pool_retry":
        assert thread.cpu_parallel_plan["fallback_to_sequential"] is True
    for index, result in enumerate(thread.results, 1):
        assert np.isfinite(result.displacements).all()
        assert np.max(np.abs(result.u - 12 * index)) < 0.1
        assert np.max(np.abs(result.v)) < 0.1
    path = tmp_path / "tracked.dicproj"
    ProjectFile.save(str(path), preset={"global_motion_comp": True},
                     results=thread.results, source_path=str(source), source_mode="folder",
                     reference_frame=thread.reference_display_frame,
                     analysis_reference_frame=thread.reference_frame)
    restored = ProjectFile.load(str(path))
    assert restored.preset["global_motion_comp"] is True
    equal_results(restored.results, thread.results)
    loader.close()


def test_batch_gmc_processes_equal_single_worker_and_memory_fallback(source, monkeypatch):
    from src.gui.batch_panel import _iter_cpu_batch_results, _prepare_batch_reference
    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *_a, **_k: True)
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    outputs = []
    for workers, memory in ((1, 2 * 1024 ** 3), (2, 2 * 1024 ** 3), (2, 0)):
        loader = ImageLoader.from_folder(str(source), start=0, end=17, step=4)
        try:
            ref, frames, start = _prepare_batch_reference(loader, None)
            plans = []
            outputs.append(list(_iter_cpu_batch_results(
                ref, ROI, params(), frames, expected=4, start_at=start,
                job_start=0, job_step=4, source=source, is_cancelled=lambda: False,
                budget={"frame_workers": workers, "subset_threads": 1,
                        "memory_budget_bytes": memory}, plan_cb=plans.append,
                loader=loader,
            )))
            assert plans[0]["mode"] == ("process" if workers == 2 and memory else "sequential")
        finally:
            loader.close()
    equal_results(outputs[0], outputs[1])
    equal_results(outputs[0], outputs[2])
    assert np.max(np.abs(outputs[1][-1].u - 48)) < 0.1


def test_tracking_cancel_ends_analysis_without_publishing_results(app, source, monkeypatch):
    from src.core import global_motion_sequence
    from src.gui.app_window import AnalysisThread
    loader = ImageLoader.from_folder(str(source))
    thread = AnalysisThread(loader, params(), roi=ROI)
    errors, done = [], []
    thread.error.connect(errors.append)
    thread.analysis_done.connect(done.append)

    def cancelled(*_a, **_k):
        thread._running = False
        raise global_motion_sequence.GlobalMotionPreparationCancelled()

    monkeypatch.setattr(global_motion_sequence, "prepare_global_motion", cancelled)
    thread.run()
    assert errors == []
    assert done == [False]
    assert not thread.results
    loader.close()
