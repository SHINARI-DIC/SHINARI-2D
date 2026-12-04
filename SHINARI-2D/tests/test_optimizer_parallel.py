"""The optimizer's threads and worker processes must not change any result."""
from __future__ import annotations

import dataclasses
import hashlib
import os
import threading
import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core import (
    hardware,
    optimizer_motion,
    optimizer_parallel,
    optimizer_stage12,
    simple_optimizer_resume,
)
from src.core import simple_optimizer_stage2 as stage2_module
from src.core.dic_engine import DICParameters
from src.core.io_handler import ImageLoader
from src.core.optimizer_event_sampler import EventSamplerConfig, screen_recording_events
from src.core.optimizer_motion import (
    FIXED_REFERENCE,
    MotionScanConfig,
    STATEFUL_REFERENCE,
    scan_loader_motion,
)
from src.core.optimizer_parallel import OptimizerPoolFailure, OptimizerProcessPool
from src.core.optimizer_stage12 import (
    Stage12Config,
    Stage12FrameState,
    Stage12Optimizer,
)
from src.core.simple_optimizer_resume import (
    Stage2ResumeCancelled,
    Stage2ResumeError,
    fingerprint_stage2_input,
)
from src.core.simple_optimizer_stage2 import (
    Stage2SimpleOptimizationCancelled,
    Stage2SimpleOptimizationError,
    run_stage2_full_recording,
)

ROI = (12, 12, 196, 136)
FRAME_COUNT = 21
NEVER = 10 ** 18
RUN_RECORD_FIELDS = (
    "preliminary_elapsed_seconds", "full_recording_elapsed_seconds",
    "result_sha256", "checkpoint_chunk_sha256", "checkpoint_run_path",
    "checkpoint_chunk_count", "checkpoint_chunk_size", "run_contract_sha256",
    "input_content_sha256", "input_file_count", "input_total_size_bytes",
)


def _speckle(height=172, width=220, seed=20261102):
    noise = np.random.default_rng(seed).normal(size=(height, width))
    image = cv2.GaussianBlur(noise.astype(np.float32), (0, 0), 1.5)
    return 128.0 + 42.0 * image / image.std()


def _moved(image, shift):
    matrix = np.asarray([[1.0, 0.0, shift], [0.0, 1.0, 0.4 * shift]], np.float32)
    return cv2.warpAffine(
        image, matrix, image.shape[::-1], flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT)


def _frames(count=FRAME_COUNT):
    base = _speckle()
    return [_moved(base, 0.15 * index) for index in range(count)]


@pytest.fixture(scope="module")
def float_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("float32")
    for index, image in enumerate(_frames()):
        assert cv2.imwrite(str(folder / f"{index:03d}.tif"), image.astype(np.float32))
    return folder


@pytest.fixture(scope="module")
def byte_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("uint8")
    for index, image in enumerate(_frames()):
        assert cv2.imwrite(
            str(folder / f"{index:03d}.png"),
            np.clip(image, 0, 255).astype(np.uint8))
    return folder


@pytest.fixture(scope="module")
def stack_file(tmp_path_factory):
    tifffile = pytest.importorskip("tifffile")
    path = tmp_path_factory.mktemp("stack") / "stack.tif"
    tifffile.imwrite(str(path), np.stack(_frames()).astype(np.float32))
    return path


def _config():
    return Stage12Config(
        subset_min=9, subset_max=21, subset_step=4, sample_frame_count=6,
        event_comparison_frame_limit=6, event_audit_frame_limit=96)


def _thread_routes_only(monkeypatch):
    monkeypatch.setattr(
        optimizer_parallel, "FULL_RECORDING_PROCESS_MIN_MATCHES", NEVER)
    monkeypatch.setattr(
        optimizer_parallel, "SUBSET_SWEEP_PROCESS_MIN_MATCHES", NEVER)


def _process_routes_always(monkeypatch):
    monkeypatch.setattr(
        optimizer_parallel, "FULL_RECORDING_PROCESS_MIN_MATCHES", 0)
    monkeypatch.setattr(
        optimizer_parallel, "SUBSET_SWEEP_PROCESS_MIN_MATCHES", 0)
    monkeypatch.setattr(
        hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    monkeypatch.setattr(stage2_module, "_PROCESS_TASK_MAX_FRAMES", 4)


@pytest.fixture
def pools(monkeypatch):
    """Record every pool started, by its worker count."""

    started = []
    original = OptimizerProcessPool.__init__

    def recording_init(self, workers, initializer, initargs):
        started.append(int(workers))
        original(self, workers, initializer, initargs)

    monkeypatch.setattr(OptimizerProcessPool, "__init__", recording_init)
    return started


def _report(loader):
    return Stage12Optimizer(
        loader, ROI, _config(), base_params=DICParameters(n_workers=3)).run()


def _stage12_values(report):
    return repr((
        report.search_range, report.comparison_step_size, report.sampled_frames,
        report.subset_results, report.search_edge_passes,
        report.event_screening, report.motion,
    ))


def _science(result):
    public = result.to_public_dict()
    return {
        key: value for key, value in public.items()
        if key not in RUN_RECORD_FIELDS}


def _full_recording(loader, report, **kwargs):
    kwargs.setdefault("base_params", DICParameters(n_workers=3))
    kwargs.setdefault("worker_threads", 3)
    return run_stage2_full_recording(loader, ROI, report, **kwargs)


# ------------------------------------------------------------------
# Image scans on threads
# ------------------------------------------------------------------
class _ListLoader:
    def __init__(self, frames):
        self.frames = frames
        self.threads = set()
        self.reads = 0

    def total_frames(self):
        return len(self.frames)

    def get_frame(self, index):
        self.threads.add(threading.get_ident())
        self.reads += 1
        return self.frames[index]


def _scan_frames():
    frames = [image.astype(np.float32) for image in _frames(34)]
    frames[9] = None
    frames[10] = np.full_like(frames[0], 128.0)
    frames[22] = frames[22][:140]
    return frames


def _event_config():
    return EventSamplerConfig(uniform_count=4, comparison_limit=8, audit_limit=12)


def test_event_threads_match_one_thread_and_read_on_the_calling_thread():
    single = screen_recording_events(
        _ListLoader(_scan_frames()), ROI, _event_config())
    loader = _ListLoader(_scan_frames())
    progress = []
    threaded = screen_recording_events(
        loader, ROI, _event_config(), max_workers=4,
        progress_cb=lambda done, total: progress.append(
            (done, total, threading.get_ident())))
    assert repr(threaded) == repr(single)
    assert threaded.input_invalid_count == single.input_invalid_count > 0
    assert loader.threads == {threading.get_ident()}
    assert [item[0] for item in progress] == list(range(1, 35))
    assert {item[2] for item in progress} == {threading.get_ident()}


def test_cancelled_event_threads_report_the_frames_they_read():
    def report(max_workers):
        loader = _ListLoader(_scan_frames())
        return screen_recording_events(
            loader, ROI, _event_config(), max_workers=max_workers,
            cancel_cb=lambda: loader.reads >= 15)

    threaded = report(4)
    assert threaded.cancelled is True
    assert threaded.all_frames_seen == 15
    assert repr(threaded) == repr(report(1))


@pytest.mark.parametrize("mode", (FIXED_REFERENCE, STATEFUL_REFERENCE))
def test_motion_threads_match_one_thread(mode):
    config = MotionScanConfig(max_samples=20)
    single = scan_loader_motion(
        _ListLoader(_scan_frames()), ROI, reference_mode=mode, config=config)
    loader = _ListLoader(_scan_frames())
    threaded = scan_loader_motion(
        loader, ROI, reference_mode=mode, config=config, max_workers=4)
    assert repr(threaded) == repr(single)
    assert loader.threads == {threading.get_ident()}


def test_cancelled_motion_threads_keep_the_pairs_they_read():
    def scan(max_workers):
        loader = _ListLoader(_scan_frames())
        return scan_loader_motion(
            loader, ROI, max_workers=max_workers,
            cancel_cb=lambda: loader.reads >= 9)

    threaded = scan(4)
    assert threaded.qc.sampled_pair_count == 8
    assert repr(threaded) == repr(scan(1))


def test_scan_exception_reaches_the_caller_on_threads(monkeypatch):
    original = optimizer_motion._estimate_pair

    def failing(ref_index, target_index, ref, target, cfg):
        if target_index == 5:
            raise MemoryError("image too large")
        return original(ref_index, target_index, ref, target, cfg)

    monkeypatch.setattr(optimizer_motion, "_estimate_pair", failing)
    with pytest.raises(MemoryError):
        scan_loader_motion(_ListLoader(_scan_frames()), ROI, max_workers=4)


def test_low_memory_keeps_the_scans_on_the_calling_thread(monkeypatch):
    monkeypatch.setattr(
        hardware, "available_memory_bytes",
        lambda: optimizer_parallel.MEMORY_RESERVE_BYTES + 1024)
    executor, window = optimizer_parallel.open_analysis_threads(4, 1024 ** 2)
    assert isinstance(executor, optimizer_parallel.InlineExecutor)
    assert window == 1


def test_frames_held_by_threads_follow_available_memory(monkeypatch):
    monkeypatch.setattr(
        hardware, "available_memory_bytes",
        lambda: optimizer_parallel.MEMORY_RESERVE_BYTES + 12 * 1024 ** 2)
    executor, window = optimizer_parallel.open_analysis_threads(4, 1024 ** 2)
    try:
        assert window == 3
    finally:
        executor.shutdown()


def test_one_worker_keeps_the_scans_on_the_calling_thread():
    executor, window = optimizer_parallel.open_analysis_threads(1, 1024)
    assert isinstance(executor, optimizer_parallel.InlineExecutor)
    assert window == 1


# ------------------------------------------------------------------
# Input hashes
# ------------------------------------------------------------------
def test_threaded_fingerprint_matches_one_file_at_a_time(byte_folder, monkeypatch):
    loader = ImageLoader.from_folder(str(byte_folder))
    threaded = fingerprint_stage2_input(loader)
    monkeypatch.setattr(simple_optimizer_resume, "_HASH_THREADS", 1)
    assert fingerprint_stage2_input(loader) == threaded
    assert [item.order for item in threaded.files] == list(range(FRAME_COUNT))
    assert [item.sha256 for item in threaded.files] == [
        hashlib.sha256(Path(item.absolute_path).read_bytes()).hexdigest()
        for item in threaded.files]
    loader.close()


def test_threaded_fingerprint_stops_on_cancel_from_the_calling_thread(byte_folder):
    loader = ImageLoader.from_folder(str(byte_folder))
    threads = set()
    calls = {"count": 0}

    def cancel():
        threads.add(threading.get_ident())
        calls["count"] += 1
        return calls["count"] > 3

    with pytest.raises(Stage2ResumeCancelled):
        fingerprint_stage2_input(loader, cancel_cb=cancel)
    assert threads == {threading.get_ident()}
    loader.close()


def test_threaded_fingerprint_reports_the_first_failing_file(
        byte_folder, monkeypatch):
    loader = ImageLoader.from_folder(str(byte_folder))
    original = simple_optimizer_resume._hash_file
    first_bad = loader.selected_source_files()[6].name

    def failing(path, cancel_cb):
        number = int(path.stem)
        if number >= 6:
            # A later file finishes first; the earliest failure still wins.
            time.sleep(0.05 if number == 6 else 0.0)
            raise Stage2ResumeError(f"could not hash input file: {path.name}")
        return original(path, cancel_cb)

    monkeypatch.setattr(simple_optimizer_resume, "_hash_file", failing)
    with pytest.raises(Stage2ResumeError, match=first_bad):
        fingerprint_stage2_input(loader)
    loader.close()


# ------------------------------------------------------------------
# Plans
# ------------------------------------------------------------------
def _profile(monkeypatch, logical, physical=None):
    monkeypatch.setattr(hardware, "detect_cached", lambda: hardware.HardwareProfile(
        logical_cores=logical, physical_cores=physical or logical, ram_gb=16.0))


def test_plan_reduces_workers_to_fit_available_memory(monkeypatch):
    _profile(monkeypatch, 24)
    reserve = optimizer_parallel.MEMORY_RESERVE_BYTES
    monkeypatch.setattr(
        hardware, "available_memory_bytes",
        lambda: reserve + 100 * 1024 ** 2 + 5 * 200 * 1024 ** 2)
    plan = optimizer_parallel.plan_optimizer_processes(
        8, worker_bytes=200 * 1024 ** 2, shared_bytes=100 * 1024 ** 2)
    assert (plan.workers, plan.reason) == (5, "memory")


def test_plan_stops_at_eight_workers_and_at_the_requests(monkeypatch):
    _profile(monkeypatch, 32)
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 128 * 1024 ** 3)
    plan = optimizer_parallel.plan_optimizer_processes(16, worker_bytes=1024)
    assert (plan.workers, plan.reason) == (8, "none")
    assert optimizer_parallel.plan_optimizer_processes(
        3, worker_bytes=1024).workers == 3
    assert optimizer_parallel.plan_optimizer_processes(
        8, worker_bytes=1024, task_count=2).workers == 2
    assert optimizer_parallel.plan_optimizer_processes(
        1, worker_bytes=1024).reason == "requested"


def test_plan_follows_logical_processors_and_unknown_memory(monkeypatch):
    _profile(monkeypatch, 4)
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 128 * 1024 ** 3)
    assert optimizer_parallel.plan_optimizer_processes(
        8, worker_bytes=1024).workers == 3
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 0)
    plan = optimizer_parallel.plan_optimizer_processes(8, worker_bytes=1024)
    assert (plan.workers, plan.reason) == (1, "memory_unknown")


def test_match_threshold_follows_the_processes_the_pc_can_run(monkeypatch):
    _profile(monkeypatch, 24)
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 128 * 1024 ** 3)

    def threshold(requested=8, **kwargs):
        plan = optimizer_parallel.plan_optimizer_processes(
            requested, worker_bytes=1024, **kwargs)
        return plan.min_matches(60_000)

    assert threshold() == 60_000
    # A short run has few tasks, and short runs set the threshold.
    assert threshold(task_count=4) == 60_000
    assert threshold(requested=4) == 120_000
    _profile(monkeypatch, 4)
    assert threshold() == 160_000
    # Workers run on every logical processor, but the core sets the speed.
    _profile(monkeypatch, 8, physical=4)
    assert optimizer_parallel.plan_optimizer_processes(
        8, worker_bytes=1024).workers == 7
    assert threshold() == 120_000
    _profile(monkeypatch, 24)
    monkeypatch.setattr(
        hardware, "available_memory_bytes",
        lambda: optimizer_parallel.MEMORY_RESERVE_BYTES + 3 * 1024)
    assert threshold() == 160_000


def _worker_estimate(shape, points, dtype=np.float32):
    return optimizer_parallel.optimizer_worker_bytes(np.empty(shape, dtype), points)


def test_worker_memory_estimate_grows_with_the_image_and_the_grid():
    small = _worker_estimate((1024, 1024), 700)
    assert _worker_estimate((4096, 4096), 700) > small
    assert _worker_estimate((1024, 1024), 7000) > small


def test_worker_memory_estimate_counts_the_float32_working_image():
    """Workers convert each image to float32 before matching it."""

    expected = _worker_estimate((300, 400), 700)
    assert _worker_estimate((300, 400), 700, np.uint8) == expected
    assert _worker_estimate((300, 400), 700, np.uint16) == expected
    assert _worker_estimate((300, 400, 3), 700, np.uint8) == expected
    assert _worker_estimate((300, 400), 700, np.float64) > expected


def test_byte_images_fit_fewer_workers_than_their_size_suggests(
        float_folder, monkeypatch):
    """A 12 MB byte image takes as much worker memory as a 48 MB float image."""

    _profile(monkeypatch, 24)
    monkeypatch.setattr(
        hardware, "available_memory_bytes", lambda: int(2.5 * 1024 ** 3))
    loader = ImageLoader.from_folder(str(float_folder))
    settings = stage2_module._PairSettings(
        SimpleNamespace(subset_size=9, step_size=27), None, 8, None)
    route = stage2_module._full_recording_process_plan(
        loader, np.zeros((3000, 4000), np.uint8), settings, 1000, 8)
    loader.close()
    assert route.plan.workers == 3


def test_reopened_loader_reads_the_same_pixels(tmp_path):
    for index in range(4):
        image = np.full((32, 32), 100 * (index + 1), dtype=np.uint16)
        image[0, 0] = 0
        assert cv2.imwrite(str(tmp_path / f"{index}.png"), image)
    parent = ImageLoader.from_folder(str(tmp_path), start=1, end=4)
    parent.get_frame(2)  # The display range comes from the first frame read.
    spec = optimizer_parallel.loader_reopen_spec(parent)
    child = optimizer_parallel.open_reopen_spec(spec)
    assert child.high_bit_display_metadata() == parent.high_bit_display_metadata()
    assert child.selected_source_files() == parent.selected_source_files()
    for index in range(3):
        assert np.array_equal(child.get_frame(index), parent.get_frame(index))
    child.close()
    parent.close()


def test_only_plain_seekable_loaders_can_be_reopened(tmp_path, stack_file):
    class Custom(ImageLoader):
        pass

    assert optimizer_parallel.loader_reopen_spec(_ListLoader([])) is None
    custom = Custom(str(stack_file))
    assert optimizer_parallel.loader_reopen_spec(custom) is None
    custom.close()
    video = ImageLoader.__new__(ImageLoader)
    video._mode = "video"
    assert optimizer_parallel.loader_reopen_spec(video) is None


# ------------------------------------------------------------------
# Full-image check in worker processes
# ------------------------------------------------------------------
@pytest.fixture(scope="module")
def float_run(float_folder):
    with pytest.MonkeyPatch.context() as patch:
        _thread_routes_only(patch)
        loader = ImageLoader.from_folder(str(float_folder))
        report = _report(loader)
        result = _full_recording(loader, report)
        loader.close()
    return report, result


@pytest.mark.parametrize("input_kind", ("float32", "uint8", "stack"))
def test_full_recording_processes_match_threads(
        input_kind, float_folder, byte_folder, stack_file, monkeypatch, pools):
    source = {
        "float32": float_folder, "uint8": byte_folder, "stack": stack_file,
    }[input_kind]
    _thread_routes_only(monkeypatch)
    loader = ImageLoader(str(source))
    report = _report(loader)
    threads = _full_recording(loader, report)
    assert pools == []

    _process_routes_always(monkeypatch)
    monkeypatch.setattr(
        optimizer_parallel, "SUBSET_SWEEP_PROCESS_MIN_MATCHES", NEVER)
    processes = _full_recording(loader, report)
    loader.close()
    assert pools == [3]
    assert _science(processes) == _science(threads)


def test_checkpoints_cross_routes(float_folder, float_run, monkeypatch, tmp_path, pools):
    """Resume in the other route, starting from saved chunks of either route."""

    report, complete = float_run
    loader = ImageLoader.from_folder(str(float_folder))
    identity = fingerprint_stage2_input(loader)

    def interrupted(root, cancel_after):
        progress = {"value": 0}
        with pytest.raises(Stage2SimpleOptimizationCancelled):
            _full_recording(
                loader, report, checkpoint_root=root, checkpoint_chunk_size=4,
                input_identity=identity,
                progress_cb=lambda done, _total: progress.update(value=done),
                cancel_cb=lambda: progress["value"] >= cancel_after)

    _process_routes_always(monkeypatch)
    interrupted(tmp_path / "from_processes", 9)
    assert pools
    _thread_routes_only(monkeypatch)
    pools.clear()
    resumed = []
    finished = _full_recording(
        loader, report, checkpoint_root=tmp_path / "from_processes",
        checkpoint_chunk_size=4, input_identity=identity,
        phase_cb=lambda phase, detail: resumed.append(detail)
        if phase == "checkpoint_resume" else None)
    assert pools == []
    assert resumed and resumed[0].startswith("pairs=8;")
    assert _science(finished) == _science(complete)

    interrupted(tmp_path / "from_threads", 9)
    _process_routes_always(monkeypatch)
    finished = _full_recording(
        loader, report, checkpoint_root=tmp_path / "from_threads",
        checkpoint_chunk_size=4, input_identity=identity)
    assert pools
    assert _science(finished) == _science(complete)
    loader.close()


def test_chunks_check_file_metadata_and_keep_the_selection_check(
        float_folder, float_run, monkeypatch, tmp_path):
    report, _complete = float_run
    _thread_routes_only(monkeypatch)
    loader = ImageLoader.from_folder(str(float_folder))
    identity = fingerprint_stage2_input(loader)
    calls = {"selection": 0, "metadata": 0}
    cls = type(identity)
    selection = cls.verify_matches_loader
    metadata = cls.verify_metadata_unchanged

    def count_selection(self, source):
        calls["selection"] += 1
        return selection(self, source)

    def count_metadata(self):
        calls["metadata"] += 1
        return metadata(self)

    monkeypatch.setattr(cls, "verify_matches_loader", count_selection)
    monkeypatch.setattr(cls, "verify_metadata_unchanged", count_metadata)
    _full_recording(
        loader, report, checkpoint_root=tmp_path / "resume",
        checkpoint_chunk_size=5, input_identity=identity)
    loader.close()
    # At the start and twice before completion; each of them and each of the
    # four chunks checks the metadata.
    assert calls == {"selection": 3, "metadata": 7}


def test_cancelling_processes_stops_quickly_and_keeps_saved_chunks(
        float_folder, float_run, monkeypatch, tmp_path, pools):
    report, _complete = float_run
    _process_routes_always(monkeypatch)
    loader = ImageLoader.from_folder(str(float_folder))
    progress = {"value": 0}
    root = tmp_path / "resume"
    with pytest.raises(Stage2SimpleOptimizationCancelled):
        _full_recording(
            loader, report, checkpoint_root=root, checkpoint_chunk_size=4,
            progress_cb=lambda done, _total: progress.update(value=done),
            cancel_cb=lambda: progress["value"] >= 6)
    loader.close()
    assert pools == [3]
    assert len(list(root.rglob("chunk_*"))) >= 1


def test_unreadable_image_raises_the_usual_error_in_processes(
        float_folder, float_run, monkeypatch, tmp_path, pools):
    report, _complete = float_run
    copy = tmp_path / "input"
    copy.mkdir()
    for path in float_folder.iterdir():
        (copy / path.name).write_bytes(path.read_bytes())
    (copy / "013.tif").write_bytes(b"this is not an image")
    _process_routes_always(monkeypatch)
    loader = ImageLoader.from_folder(str(copy))
    root = tmp_path / "resume"
    with pytest.raises(
            Stage2SimpleOptimizationError, match="could not read frame 13"):
        _full_recording(
            loader, report, checkpoint_root=root, checkpoint_chunk_size=4)
    loader.close()
    assert pools
    assert sorted(path.name for path in root.rglob("chunk_*"))[-1].endswith("000012")


def _crashing_full_recording_task(first_target, stop_target):
    if first_target > 1:
        os._exit(7)
    return stage2_module._full_recording_worker_task(first_target, stop_target)


def test_broken_full_recording_pool_continues_on_threads(
        float_folder, float_run, monkeypatch, pools):
    report, complete = float_run
    _process_routes_always(monkeypatch)
    monkeypatch.setattr(
        optimizer_parallel, "SUBSET_SWEEP_PROCESS_MIN_MATCHES", NEVER)
    monkeypatch.setattr(
        stage2_module, "_full_recording_worker_task", _crashing_full_recording_task,
        raising=True)
    loader = ImageLoader.from_folder(str(float_folder))
    result = _full_recording(loader, report)
    loader.close()
    assert pools
    assert _science(result) == _science(complete)


def test_pool_that_cannot_start_continues_on_threads(
        float_folder, float_run, monkeypatch):
    report, complete = float_run
    _process_routes_always(monkeypatch)

    def refuse(self, workers, initializer, initargs):
        raise OptimizerPoolFailure("no processes today")

    monkeypatch.setattr(OptimizerProcessPool, "__init__", refuse)
    loader = ImageLoader.from_folder(str(float_folder))
    result = _full_recording(loader, report)
    loader.close()
    assert _science(result) == _science(complete)


def test_custom_loader_stays_on_threads(float_folder, float_run, monkeypatch, pools):
    report, complete = float_run

    class Custom(ImageLoader):
        pass

    _process_routes_always(monkeypatch)
    loader = Custom(str(float_folder))
    result = _full_recording(loader, report)
    loader.close()
    assert pools == []
    assert _science(result) == _science(complete)


def test_low_memory_keeps_the_full_recording_on_threads(
        float_folder, float_run, monkeypatch, pools):
    report, _complete = float_run
    _process_routes_always(monkeypatch)
    monkeypatch.setattr(
        hardware, "available_memory_bytes", lambda: 512 * 1024 ** 2)
    loader = ImageLoader.from_folder(str(float_folder))
    _full_recording(loader, report)
    loader.close()
    assert pools == []


def test_one_worker_stays_on_threads(float_folder, float_run, monkeypatch, pools):
    report, _complete = float_run
    _process_routes_always(monkeypatch)
    loader = ImageLoader.from_folder(str(float_folder))
    _full_recording(
        loader, report, base_params=DICParameters(n_workers=1), worker_threads=8)
    _full_recording(loader, report, worker_threads=1)
    Stage12Optimizer(
        loader, ROI, _config(), base_params=DICParameters(n_workers=1)).run()
    loader.close()
    assert pools == []


def test_short_input_stays_on_threads_with_the_normal_limits(
        float_folder, monkeypatch, pools):
    monkeypatch.setattr(
        hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    loader = ImageLoader.from_folder(str(float_folder), end=12)
    report = _report(loader)
    _full_recording(loader, report)
    loader.close()
    assert pools == []


def test_full_recording_route_follows_the_match_count(float_folder, monkeypatch):
    """20 frames of 700 points repay the workers; shorter runs do not."""

    monkeypatch.setattr(
        hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    _profile(monkeypatch, 24)
    loader = ImageLoader.from_folder(str(float_folder))
    settings = stage2_module._PairSettings(
        SimpleNamespace(subset_size=9, step_size=4), None, 8, None)
    reference = np.zeros((116, 116), dtype=np.float32)
    points = optimizer_parallel.grid_point_count(reference.shape, None, 9, 4)
    assert points == 729

    def route(pairs):
        return stage2_module._full_recording_process_plan(
            loader, reference, settings, pairs, 8)

    limit = optimizer_parallel.FULL_RECORDING_PROCESS_MIN_MATCHES
    assert route((limit - 1) // (2 * points)) is None
    short = route(limit // (2 * points) + 1)
    assert (short.task_frames, short.plan.workers) == (4, 4)
    long = route(1000)
    assert (long.task_frames, long.plan.workers) == (16, 8)
    loader.close()


def test_full_recording_route_needs_more_matches_with_fewer_processes(
        float_folder, monkeypatch):
    monkeypatch.setattr(
        hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    _profile(monkeypatch, 4)
    loader = ImageLoader.from_folder(str(float_folder))
    settings = stage2_module._PairSettings(
        SimpleNamespace(subset_size=9, step_size=4), None, 8, None)
    reference = np.zeros((116, 116), dtype=np.float32)
    points = optimizer_parallel.grid_point_count(reference.shape, None, 9, 4)

    def route(pairs):
        return stage2_module._full_recording_process_plan(
            loader, reference, settings, pairs, 8)

    needed = optimizer_parallel.FULL_RECORDING_PROCESS_MIN_MATCHES * 8 // 3
    assert route((needed - 1) // (2 * points)) is None
    assert route(needed // (2 * points) + 1).plan.workers == 3
    loader.close()


# ------------------------------------------------------------------
# Candidate sweep in worker processes
# ------------------------------------------------------------------
def test_sweep_processes_match_threads(float_folder, byte_folder, monkeypatch, pools):
    for source in (float_folder, byte_folder):
        _thread_routes_only(monkeypatch)
        loader = ImageLoader.from_folder(str(source))
        threads = _report(loader)
        assert pools == []
        _process_routes_always(monkeypatch)
        monkeypatch.setattr(
            optimizer_parallel, "FULL_RECORDING_PROCESS_MIN_MATCHES", NEVER)
        phases = []
        progress = []
        processes = Stage12Optimizer(
            loader, ROI, _config(), base_params=DICParameters(n_workers=3),
            phase_cb=lambda phase, detail: phases.append((phase, detail)),
            progress_cb=lambda done, _total: progress.append(done),
        ).run()
        loader.close()
        assert pools == [3]
        pools.clear()
        assert _stage12_values(processes) == _stage12_values(threads)
        details = [detail for phase, detail in phases if phase == "subset_sweep"]
        assert [item.split(";")[0] for item in details] == [
            "subset=9", "subset=13", "subset=17", "subset=21"]
        assert progress == sorted(progress)


def _edge_sweep_input(shift=11):
    """Frames whose points all land on the search edge of a radius of 12."""

    base = _speckle(height=180, width=240, seed=7)
    reference = base.astype(np.float32)
    target = _moved(base, float(shift)).astype(np.float32)
    frames = {0: reference}
    states = []
    for index in (1, 2):
        frames[index] = target
        states.append(Stage12FrameState(index, True, "usable", 40.0, 120.0, True))
    return reference, frames, tuple(states)


def _sweep_works(config, monkeypatch, *, processes):
    reference, frames, states = _edge_sweep_input()
    optimizer = Stage12Optimizer(
        _ListLoader([]), (60, 50, 140, 90), config,
        base_params=DICParameters(n_workers=3))
    if processes:
        _process_routes_always(monkeypatch)
    else:
        _thread_routes_only(monkeypatch)
    try:
        return optimizer._subset_sweep(
            config.subset_sizes(), 12, 12, reference, frames, states,
            pass_number=1, progress_start=0, progress_span=1)
    finally:
        optimizer._close_sweep_processes(abort=True)


@pytest.mark.parametrize("limits,reason", (
    (lambda hits: (max(hits), max(hits)), "global_limit"),
    (lambda hits: (max(hits), sum(hits) - 1), "global_limit"),
    (lambda hits: (max(hits) - 1, 2 * max(hits)), "per_candidate_limit"),
), ids=("after_the_first", "after_the_third", "one_candidate"))
def test_total_edge_limit_matches_the_candidate_order(
        limits, reason, monkeypatch, pools):
    wide = dataclasses.replace(
        _config(), subset_min=11, subset_max=23, subset_step=4)
    hits = [
        work.raw_edge_hit_count
        for work in _sweep_works(wide, monkeypatch, processes=False)]
    assert min(hits) > 8
    per_candidate, total = limits(hits)
    config = dataclasses.replace(
        wide,
        search_edge_max_raw_hits_per_candidate=per_candidate,
        search_edge_max_raw_hits_total=total,
    )
    threads = _sweep_works(config, monkeypatch, processes=False)
    assert pools == []
    assert reason in {work.raw_edge_hit_overflow_reason for work in threads}
    processes = _sweep_works(config, monkeypatch, processes=True)
    assert pools == [3]
    assert repr(processes) == repr(threads)


def test_second_sweep_reuses_the_workers(monkeypatch, pools):
    config = dataclasses.replace(
        _config(), subset_min=11, subset_max=23, subset_step=6)
    reference, frames, states = _edge_sweep_input()
    _process_routes_always(monkeypatch)
    optimizer = Stage12Optimizer(
        _ListLoader([]), (60, 50, 140, 90), config,
        base_params=DICParameters(n_workers=3))
    try:
        for pass_number, search in ((1, 12), (2, 16)):
            assert optimizer._subset_sweep(
                config.subset_sizes(), search, 12, reference, frames, states,
                pass_number=pass_number, progress_start=0, progress_span=1)
    finally:
        optimizer._close_sweep_processes(abort=False)
    assert pools == [3]


def _shared_name(monkeypatch):
    names = []
    original = optimizer_parallel.SharedFrameStack.__init__

    def recording(self, frames):
        original(self, frames)
        names.append(self.name)

    monkeypatch.setattr(optimizer_parallel.SharedFrameStack, "__init__", recording)
    return names


def _assert_released(name):
    deadline = time.monotonic() + 5.0
    while True:
        try:
            block = SharedMemory(name=name)
        except FileNotFoundError:
            return
        block.close()
        assert time.monotonic() < deadline, f"shared memory still open: {name}"
        time.sleep(0.05)


def test_shared_memory_is_released_after_a_run(float_folder, monkeypatch):
    names = _shared_name(monkeypatch)
    _process_routes_always(monkeypatch)
    loader = ImageLoader.from_folder(str(float_folder))
    _report(loader)
    loader.close()
    assert len(names) == 1
    _assert_released(names[0])


def test_cancelled_sweep_releases_shared_memory(float_folder, monkeypatch):
    names = _shared_name(monkeypatch)
    _process_routes_always(monkeypatch)
    loader = ImageLoader.from_folder(str(float_folder))
    candidates = []

    def phase(name, detail):
        if name == "subset_sweep":
            candidates.append(detail)

    report = Stage12Optimizer(
        loader, ROI, _config(), base_params=DICParameters(n_workers=3),
        phase_cb=phase, cancel_cb=lambda: bool(candidates),
    ).run()
    loader.close()
    assert report.cancelled is True
    assert report.subset_results == ()
    assert len(names) == 1
    _assert_released(names[0])


def _crashing_sweep_task(subset, search_range, step_size):
    if subset > 13:
        os._exit(7)
    return optimizer_stage12._sweep_worker_task(subset, search_range, step_size)


def _failing_sweep_task(subset, search_range, step_size):
    if subset == 13:
        return None
    return optimizer_stage12._sweep_worker_task(subset, search_range, step_size)


def _failing_frame_sweep_task(subset, search_range, step_size):
    """Raise on one frame of one candidate, inside the worker only."""

    engine = optimizer_stage12.DICEngine
    original = engine.process_frame
    calls = {"count": 0}

    def fail_second_frame(self, image, *args, **kwargs):
        calls["count"] += 1
        if subset == 13 and calls["count"] == 2:
            raise MemoryError("simulated allocation failure in a worker")
        return original(self, image, *args, **kwargs)

    engine.process_frame = fail_second_frame
    try:
        return optimizer_stage12._sweep_worker_task(subset, search_range, step_size)
    finally:
        engine.process_frame = original


@pytest.mark.parametrize(
    "task", (_crashing_sweep_task, _failing_sweep_task, _failing_frame_sweep_task),
    ids=("broken_pool", "failed_candidate", "failed_frame"))
def test_sweep_failures_continue_in_this_process(
        task, float_folder, float_run, monkeypatch, pools):
    expected, _complete = float_run
    names = _shared_name(monkeypatch)
    _process_routes_always(monkeypatch)
    monkeypatch.setattr(optimizer_stage12, "_sweep_worker_task", task, raising=True)
    loader = ImageLoader.from_folder(str(float_folder))
    report = _report(loader)
    loader.close()
    assert pools == [3]
    assert _stage12_values(report) == _stage12_values(expected)
    _assert_released(names[0])


def test_sweep_route_counts_the_matches_of_small_subsets(monkeypatch):
    """Threads already run large subsets in parallel, so they do not count."""

    monkeypatch.setattr(
        hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    monkeypatch.setattr(
        optimizer_parallel, "SUBSET_SWEEP_PROCESS_MIN_MATCHES", 10)
    reference, frames, states = _edge_sweep_input()
    started = []
    monkeypatch.setattr(
        optimizer_parallel.SharedFrameStack, "__init__",
        lambda self, _frames: started.append(1) or (_ for _ in ()).throw(OSError()))
    config = dataclasses.replace(
        _config(), subset_min=41, subset_max=47, subset_step=6)

    def uses_processes(subsets):
        optimizer = Stage12Optimizer(
            _ListLoader([]), (60, 50, 140, 90), config,
            base_params=DICParameters(n_workers=3))
        started.clear()
        assert not optimizer._ensure_sweep_processes(
            subsets, 12, 12, reference, frames, states)
        return bool(started)

    assert uses_processes((41, 47)) is False
    assert uses_processes((33, 41, 47)) is True


@pytest.mark.parametrize("logical,uses_processes", ((24, True), (4, False)))
def test_sweep_route_needs_more_matches_with_fewer_processes(
        logical, uses_processes, monkeypatch):
    _profile(monkeypatch, logical)
    monkeypatch.setattr(
        hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    reference, frames, states = _edge_sweep_input()
    roi = (60, 50, 140, 90)
    config = dataclasses.replace(
        _config(), subset_min=11, subset_max=23, subset_step=6)
    subsets = config.subset_sizes()
    points = optimizer_stage12._expected_point_count(
        reference,
        optimizer_stage12._common_grid_roi(reference, roi, 11, 23), 11, 12)
    monkeypatch.setattr(
        optimizer_parallel, "SUBSET_SWEEP_PROCESS_MIN_MATCHES",
        2 * points * len(subsets))
    started = []
    monkeypatch.setattr(
        optimizer_parallel.SharedFrameStack, "__init__",
        lambda self, _frames: started.append(1) or (_ for _ in ()).throw(OSError()))
    optimizer = Stage12Optimizer(
        _ListLoader([]), roi, config, base_params=DICParameters(n_workers=8))
    assert not optimizer._ensure_sweep_processes(
        subsets, 12, 12, reference, frames, states)
    assert bool(started) is uses_processes


def test_mixed_frame_shapes_stay_on_threads(monkeypatch, pools):
    reference, frames, states = _edge_sweep_input()
    frames[2] = frames[2][:-4, :-4]
    _process_routes_always(monkeypatch)
    config = dataclasses.replace(
        _config(), subset_min=11, subset_max=23, subset_step=6)
    optimizer = Stage12Optimizer(
        _ListLoader([]), (60, 50, 140, 90), config,
        base_params=DICParameters(n_workers=3))
    assert not optimizer._ensure_sweep_processes(
        config.subset_sizes(), 12, 12, reference, frames, states)
    assert pools == []


def test_low_memory_keeps_the_sweep_on_threads(float_folder, monkeypatch, pools):
    _process_routes_always(monkeypatch)
    monkeypatch.setattr(
        hardware, "available_memory_bytes", lambda: 512 * 1024 ** 2)
    loader = ImageLoader.from_folder(str(float_folder))
    _report(loader)
    loader.close()
    assert pools == []


# ------------------------------------------------------------------
# The route used by the application
# ------------------------------------------------------------------
def test_worker_thread_starts_processes_and_matches_threads(
        float_folder, float_run, monkeypatch, pools, app):
    """Run the QThread of the application, as the optimizer button does."""

    from src.gui.app_window import _PracticalOptWorker

    _report_unused, complete = float_run
    _process_routes_always(monkeypatch)
    loader = ImageLoader.from_folder(str(float_folder))
    worker = _PracticalOptWorker(
        loader, ROI,
        SimpleNamespace(
            uniform_n_frames=6, subset_min=9, subset_max=21, subset_step=4),
        base_params=DICParameters(n_workers=3),
    )
    results, errors = [], []
    worker.stage2_full_result.connect(results.append)
    worker.error.connect(errors.append)
    worker.start()
    deadline = time.monotonic() + 120.0
    while not worker.isFinished() and time.monotonic() < deadline:
        app.processEvents()
        worker.wait(50)
    assert worker.isFinished()
    app.processEvents()
    assert errors == []
    assert pools == [3, 3]
    assert len(results) == 1
    assert _science(results[0]) == _science(complete)
