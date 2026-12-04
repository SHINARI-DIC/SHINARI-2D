"""Thread and process plans for the optimizer's subset comparison.

Every path here must return the same numbers as the single-threaded loop; only
the wall-clock time changes. Three independent checks choose the route:

* the configured worker count and logical processors set an upper limit;
* a count of template matches keeps short runs on the existing thread route,
  where starting processes would cost more than it saves; the count rises on
  a PC that can run fewer processes;
* available memory lowers the worker count, or keeps the thread route.

Process workers set DIC and OpenCV thread counts to one. Windows uses the spawn
start method, so worker functions live at module level.
"""
from __future__ import annotations

from concurrent.futures import (
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass
import logging
import multiprocessing
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.core import hardware

logger = logging.getLogger(__name__)

MIB = 1024 ** 2
MAX_PROCESS_WORKERS = 8
MAX_ANALYSIS_THREADS = 4
# Memory kept free while workers run. On a 16 GiB PC, available memory moved by
# up to about 0.4 GiB from one run of the same job to the next.
MEMORY_RESERVE_BYTES = int(0.4 * 1024 ** 3)
# One worker's private memory: interpreter and libraries, working images, and
# result arrays. Pages shared between processes are counted separately.
_WORKER_BASE_BYTES = 80 * MIB
_WORKER_FRAME_COPIES = 12
_WORKER_POINT_BYTES = 512
_WORKING_PIXEL_BYTES = 4
# Least template matches that repay starting worker processes on a PC that can
# run eight of them. On threads a small subset spends most of its time waiting
# for the Python interpreter lock, so processes save a nearly fixed time per
# match. A sweep keeps its tasks whole candidates, so it needs more matches than
# the full-image check to gain. OptimizerProcessPlan.min_matches scales these.
FULL_RECORDING_PROCESS_MIN_MATCHES = 20_000
SUBSET_SWEEP_PROCESS_MIN_MATCHES = 60_000
# Larger subsets spend their time inside OpenCV, where threads already run in
# parallel, so a sweep counts only the matches of candidates up to this size.
SUBSET_SWEEP_GAIN_MAX_SUBSET = 33
# Frames held by the analysis threads may take this fraction of the memory
# left after the reserve.
_THREAD_WINDOW_MEMORY_FRACTION = 0.25
_POLL_SECONDS = 0.1


class OptimizerPoolFailure(RuntimeError):
    """The process pool could not start or stopped working."""


class OptimizerPoolCancelled(RuntimeError):
    """The caller requested cancellation while waiting for a result."""


# ------------------------------------------------------------------
# Plans
# ------------------------------------------------------------------
def configured_worker_limit(params: object) -> int:
    """Return the worker request of ``params``; zero selects the hardware policy."""

    requested = int(getattr(params, "n_workers", 0) or 0)
    if requested > 0:
        return requested
    return hardware.detect_cached().subset_thread_workers()


def grid_point_count(
    shape: Sequence[int],
    roi: Optional[Sequence[int]],
    subset_size: int,
    step_size: int,
) -> int:
    """Count the DIC points of one image, as the engine's grid places them."""

    height, width = (int(value) for value in tuple(shape)[:2])
    rx, ry, rw, rh = (
        (0, 0, width, height) if roi is None
        else (int(value) for value in roi))
    half = int(subset_size) // 2
    step = max(1, int(step_size))
    rows = len(range(max(half, ry + half), min(height - half, ry + rh - half), step))
    cols = len(range(max(half, rx + half), min(width - half, rx + rw - half), step))
    return rows * cols


def optimizer_worker_bytes(frame: np.ndarray, grid_points: int) -> int:
    """Estimate one worker's peak memory, excluding pages shared with others.

    The estimate grows with the image, because each worker keeps its working
    images, and with the point grid, because of the result arrays. The engine
    works in float32, so an image of a smaller pixel type counts at that size.
    """

    image = np.asarray(frame)
    height, width = image.shape[:2]
    frame_bytes = max(image.nbytes, _WORKING_PIXEL_BYTES * height * width)
    return (
        _WORKER_BASE_BYTES
        + _WORKER_FRAME_COPIES * int(frame_bytes)
        + _WORKER_POINT_BYTES * max(0, int(grid_points))
    )


@dataclass(frozen=True)
class OptimizerProcessPlan:
    """Worker count and the memory values that selected it.

    ``workers`` below two selects the thread route. ``reason`` is ``none``,
    ``requested`` (the configured limit, the processors or a run of fewer than two
    tasks allow one worker),
    ``memory`` or ``memory_unknown``. ``capacity`` is what the configured
    limit, the physical cores and memory allow (for a plan of two or more
    workers), before counting the run's
    tasks. Logical processors of one core share its speed, so they do not add
    to it, although a worker may still run on each of them.
    """

    workers: int
    reason: str
    worker_bytes: int
    shared_bytes: int
    available_bytes: int
    capacity: int

    def min_matches(self, eight_worker_matches: int) -> int:
        """Scale a match threshold set for eight workers to this capacity.

        Fewer processes save less per match, while starting them costs about
        the same. Capacity is used rather than ``workers``, because a short
        run with few tasks is what the thresholds were measured on.
        """

        return (
            int(eight_worker_matches) * MAX_PROCESS_WORKERS
            // max(1, self.capacity)
        )


def plan_optimizer_processes(
    requested_workers: int,
    *,
    worker_bytes: int,
    shared_bytes: int = 0,
    task_count: Optional[int] = None,
) -> OptimizerProcessPlan:
    """Choose a worker count that fits the requests and the available memory."""

    profile = hardware.detect_cached()
    allowed = min(
        MAX_PROCESS_WORKERS,
        int(requested_workers),
        profile.frame_process_workers(),
    )
    ceiling = allowed if task_count is None else min(allowed, int(task_count))
    available = hardware.available_memory_bytes()

    def plan(workers: int, reason: str, capacity: int) -> OptimizerProcessPlan:
        return OptimizerProcessPlan(
            int(workers), reason, int(worker_bytes), int(shared_bytes),
            int(available), int(capacity))

    if ceiling < 2:
        return plan(1, "requested", allowed)
    if available <= 0:
        return plan(1, "memory_unknown", 1)
    budget = available - MEMORY_RESERVE_BYTES - int(shared_bytes)
    fitting = max(0, budget) // max(1, int(worker_bytes))
    if fitting < 2:
        return plan(1, "memory", 1)
    workers = min(ceiling, fitting)
    return plan(
        workers, "memory" if workers < ceiling else "none",
        min(allowed, fitting, profile.physical_cores))


# ------------------------------------------------------------------
# Threads for the image scans
# ------------------------------------------------------------------
class InlineExecutor:
    """Run submitted calls at once, keeping the single-threaded order."""

    def submit(self, function: Callable[..., Any], *args: Any) -> Future:
        future: Future = Future()
        try:
            future.set_result(function(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        return None


def open_analysis_threads(
    max_workers: int,
    held_bytes: int,
) -> Tuple[Any, int]:
    """Return an executor and how many frames may be in flight at once.

    Each frame in flight holds about ``held_bytes``. The frames waiting for a
    thread may use a quarter of the memory left after the reserve. Fewer than
    two in flight, or one worker, runs the calculation on the calling thread.
    """

    workers = min(
        max(1, int(max_workers)), MAX_ANALYSIS_THREADS,
        hardware.detect_cached().logical_cores,
    )
    if workers < 2:
        return InlineExecutor(), 1
    budget = _THREAD_WINDOW_MEMORY_FRACTION * max(
        0, hardware.available_memory_bytes() - MEMORY_RESERVE_BYTES)
    window = min(2 * workers, int(budget // max(1, int(held_bytes))))
    if window < 2:
        return InlineExecutor(), 1
    return ThreadPoolExecutor(
        max_workers=min(workers, window),
        thread_name_prefix="optimizer-scan",
    ), window


# ------------------------------------------------------------------
# Reopening an input in a worker process
# ------------------------------------------------------------------
@dataclass(frozen=True)
class LoaderReopenSpec:
    """What a worker needs to read the same pixels as the parent's loader."""

    source_path: str
    start: int
    end: Optional[int]
    step: int
    folder_order: str
    files: Optional[Tuple[str, ...]]
    intensity_region: Optional[Tuple[Any, ...]]
    display_range: Optional[Tuple[float, float]]
    display_source: Optional[str]


def loader_reopen_spec(loader: object) -> Optional[LoaderReopenSpec]:
    """Return a reopening recipe, or None when a worker cannot reopen ``loader``.

    Image folders and multi-page TIFF files can be read at any index from any
    process. Videos are read in sequence, so they stay on the thread route, as
    do other loader classes. The parent's display range is passed on because
    it depends on which frame was read first; the file list is passed so
    every worker reads the files the parent selected.
    """

    from src.core.io_handler import ImageLoader

    if type(loader) is not ImageLoader or loader.mode not in (
            "folder", "multipage_tif"):
        return None
    files = (
        tuple(str(path) for path in loader._sorted_image_files())
        if loader.mode == "folder" else None)
    display = getattr(loader, "_float_display_range", None)
    region = loader.analysis_intensity_region
    return LoaderReopenSpec(
        source_path=str(loader.source_path),
        start=int(loader.start),
        end=None if loader.end is None else int(loader.end),
        step=int(loader.step),
        folder_order=str(loader.folder_order),
        files=files,
        intensity_region=None if region is None else tuple(region),
        display_range=None if display is None else tuple(display),
        display_source=getattr(loader, "_float_display_source", None),
    )


def open_reopen_spec(spec: LoaderReopenSpec):
    """Open the loader described by ``spec`` inside a worker process."""

    from src.core.io_handler import ImageLoader

    loader = ImageLoader(
        spec.source_path, start=spec.start, end=spec.end, step=spec.step,
        folder_order=spec.folder_order,
    )
    loader.set_analysis_intensity_region(spec.intensity_region)
    if spec.files is not None:
        loader._files_cache = [Path(path) for path in spec.files]
    if spec.display_range is not None:
        loader.inherit_high_bit_display_range(SimpleNamespace(
            _float_display_range=tuple(spec.display_range),
            _float_display_source=spec.display_source,
        ))
    return loader


# ------------------------------------------------------------------
# Process pool
# ------------------------------------------------------------------
class OptimizerProcessPool:
    """Long-lived worker processes whose results are collected in submit order.

    ``initializer`` receives a shared cancellation event first. Workers stop
    between frames once it is set. Any pool-level failure, including a failure
    to start, raises :class:`OptimizerPoolFailure` so that the caller can
    continue on the thread route.
    """

    def __init__(
        self,
        workers: int,
        initializer: Callable[..., None],
        initargs: Tuple[Any, ...],
    ) -> None:
        self.workers = int(workers)
        self._closed = False
        try:
            context = multiprocessing.get_context("spawn")
            self.cancel_event = context.Event()
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=context,
                initializer=initializer,
                initargs=(self.cancel_event, *initargs),
            )
        except (OSError, ValueError, ImportError) as exc:
            self._closed = True
            raise OptimizerPoolFailure(str(exc)) from exc

    def submit(self, function: Callable[..., Any], *args: Any) -> Future:
        try:
            return self._executor.submit(function, *args)
        except (OSError, RuntimeError, ValueError) as exc:
            raise OptimizerPoolFailure(str(exc)) from exc

    def result(
        self,
        future: Future,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> Any:
        """Wait for one result while watching for cancellation."""

        while not future.done():
            if cancel_cb is not None and bool(cancel_cb()):
                raise OptimizerPoolCancelled("optimizer pool was cancelled")
            wait((future,), timeout=_POLL_SECONDS)
        try:
            return future.result()
        except Exception as exc:
            # Tasks report their own errors in their results, so an exception
            # here means that the pool or the transfer of a result failed.
            raise OptimizerPoolFailure(str(exc) or type(exc).__name__) from exc

    def close(self, *, abort: bool = False) -> None:
        """Release the workers; ``abort`` stops work that is still running."""

        if self._closed:
            return
        self._closed = True
        try:
            if abort:
                self.cancel_event.set()
                # Available from Python 3.14. Otherwise workers notice the
                # event at their next frame and shutdown waits for them.
                terminate = getattr(self._executor, "terminate_workers", None)
                if callable(terminate):
                    terminate()
        except Exception:
            logger.warning("Could not stop the optimizer workers", exc_info=True)
        try:
            self._executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            logger.warning("Could not close the optimizer pool", exc_info=True)


# ------------------------------------------------------------------
# Frames shared with workers
# ------------------------------------------------------------------
class SharedFrameStack:
    """Equal-shaped frames in shared memory, read by worker processes.

    The parent always closes and unlinks the block, on every route, through
    :meth:`close`.
    """

    def __init__(self, frames: Mapping[int, np.ndarray]) -> None:
        arrays = [np.asarray(frame) for frame in frames.values()]
        self.indices = tuple(int(index) for index in frames)
        self.shape = (len(arrays),) + tuple(arrays[0].shape)
        self.dtype = arrays[0].dtype.str
        self._memory: Optional[SharedMemory] = SharedMemory(
            create=True, size=max(1, sum(item.nbytes for item in arrays)))
        self.name = self._memory.name
        try:
            view = np.ndarray(
                self.shape, dtype=arrays[0].dtype, buffer=self._memory.buf)
            for position, image in enumerate(arrays):
                view[position] = image
            del view
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        memory, self._memory = self._memory, None
        if memory is None:
            return
        memory.close()
        memory.unlink()


def shared_frames_fit(frames: Mapping[int, np.ndarray]) -> bool:
    """Return whether all frames share one shape and pixel type."""

    arrays = [np.asarray(frame) for frame in frames.values()]
    return bool(arrays) and all(
        item.shape == arrays[0].shape and item.dtype == arrays[0].dtype
        for item in arrays)


def shared_frames_bytes(frames: Mapping[int, np.ndarray]) -> int:
    return sum(int(np.asarray(frame).nbytes) for frame in frames.values())


def attach_shared_frames(
    name: str,
    shape: Tuple[int, ...],
    dtype: str,
    indices: Sequence[int],
) -> Tuple[SharedMemory, Dict[int, np.ndarray]]:
    """Return read-only views of the parent's frames inside a worker."""

    memory = SharedMemory(name=name)
    stack = np.ndarray(shape, dtype=np.dtype(dtype), buffer=memory.buf)
    stack.flags.writeable = False
    return memory, {
        int(index): stack[position]
        for position, index in enumerate(indices)
    }


__all__ = [
    "FULL_RECORDING_PROCESS_MIN_MATCHES",
    "InlineExecutor",
    "LoaderReopenSpec",
    "OptimizerPoolCancelled",
    "OptimizerPoolFailure",
    "OptimizerProcessPlan",
    "OptimizerProcessPool",
    "SUBSET_SWEEP_PROCESS_MIN_MATCHES",
    "SharedFrameStack",
    "attach_shared_frames",
    "configured_worker_limit",
    "grid_point_count",
    "loader_reopen_spec",
    "open_analysis_threads",
    "open_reopen_spec",
    "optimizer_worker_bytes",
    "plan_optimizer_processes",
    "shared_frames_bytes",
    "shared_frames_fit",
]
