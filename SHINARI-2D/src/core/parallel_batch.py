"""Analyze fixed-reference image sequences using CPU worker processes.

Frames are submitted in chunks and results are yielded in input order.
The memory planner can reduce concurrency or select sequential execution.
Throughput depends on the images, hardware, data transfer, and process
startup cost; process parallelism does not guarantee a speedup.

Reference updates, adaptive references and fixed-reference carryover are
unsupported because they require sequential frames. Workers set DIC and OpenCV thread counts to one
to limit nested parallelism. Windows uses the spawn start method: worker
functions are defined at module level, and callers must use an importable
entry module with process creation guarded by ``if __name__ == "__main__"``.
"""
from __future__ import annotations

import itertools
import logging
import multiprocessing
import os
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.core.dic_engine import DICEngine, DICParameters, DICResult
from src.i18n import tr

logger = logging.getLogger(__name__)

_WORKER: dict = {}


def _auto_procs() -> int:
    # Use the hardware profile's worker limit. If detection fails, use
    # 90% of logical processors, rounded down and bounded by one and 32.
    try:
        from src.core.hardware import detect_cached
        return detect_cached().frame_process_workers()
    except Exception:
        n = os.cpu_count() or 4
        return max(1, min(32, int(n * 0.9)))


def _init_worker(ref: np.ndarray, roi, params: DICParameters, cancel_event=None,
                 done_counter=None) -> None:
    """Initialize one CPU engine and its reference image per worker process.

    ``done_counter`` (a shared integer) counts frames finished by any worker,
    so the parent can report progress before a whole chunk returns.
    """
    from src.core.hardware import limit_native_threads
    _WORKER["native_thread_limit"] = limit_native_threads()
    # Disable thread parallelism within the worker since we are already
    # process-parallel
    params.n_workers = 1
    params.use_gpu = False
    # Device selection belongs to the parent orchestration layer; this is
    # always a CPU process-pool worker.
    eng = DICEngine(params)
    _WORKER["cancel_event"] = cancel_event
    _WORKER["done_counter"] = done_counter
    set_cancel = getattr(eng, "set_cancellation_check", None)
    if callable(set_cancel):
        set_cancel(None if cancel_event is None else cancel_event.is_set)
    eng.set_reference_image(ref, roi)
    _WORKER["eng"] = eng


def _process_chunk(payload: Tuple[int, List[np.ndarray]]) -> Tuple[int, List[DICResult]]:
    start, frames = payload[:2]
    transforms = payload[2] if len(payload) == 3 else None
    eng: DICEngine = _WORKER["eng"]
    cancel_event = _WORKER.get("cancel_event")
    done_counter = _WORKER.get("done_counter")
    results = []
    for index, frame in enumerate(frames):
        if cancel_event is not None and cancel_event.is_set():
            return start, []
        result = eng.process_frame(frame, **(
            {"global_motion_transform": transforms[index]}
            if transforms is not None else {}))
        if cancel_event is not None and cancel_event.is_set():
            return start, []
        results.append(result)
        if done_counter is not None:
            with done_counter.get_lock():
                done_counter.value += 1
    return start, results


def _chunked(frames: Sequence[np.ndarray], size: int):
    buf: List[np.ndarray] = []
    start = 0
    for i, f in enumerate(frames):
        buf.append(f)
        if len(buf) >= size:
            yield (start, buf)
            start = i + 1
            buf = []
    if buf:
        yield (start, buf)


def worker_reduction_message(plan_info: Dict[str, Any]) -> str:
    """Describe an actual reduction in frame workers without blocking analysis."""
    reason = plan_info.get("reduction_reason", "none")
    workers = int(plan_info.get("planned_workers", 1))
    if reason == "memory":
        if workers >= 2:
            return tr("メモリの空きに合わせ、並列数を {requested} から {workers} に減らします。\n"
                      "ほかのアプリを閉じて解析し直すと速くなる場合があります。").format(
                requested=int(plan_info.get("requested_workers", 1)), workers=workers)
        return tr("メモリの空きが足りないため、1枚ずつ解析します。\n"
                  "ほかのアプリを閉じて解析し直すと速くなる場合があります。")
    if reason == "memory_unknown":
        return tr("メモリの空きを確認できないため、1枚ずつ解析します。")
    if reason == "pool_failed":
        return tr("並列での解析に失敗したため、最初から1枚ずつ解析し直します。")
    return ""


def iter_chunk_results(
    ref: np.ndarray,
    roi,
    params: DICParameters,
    frame_iter,
    n_procs: Optional[int] = None,
    chunk: int = 8,
    max_inflight: Optional[int] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
    status_cb: Optional[Callable[[str], None]] = None,
    plan_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    memory_budget_bytes: Optional[int] = None,
    global_motion_transforms=None,
    frames_done_cb: Optional[Callable[[int], None]] = None,
):
    """Process a frame sequence with streaming process parallelism, yielding
    results in input order.

    Submit and collect chunks incrementally. The memory plan limits worker
    count, chunk size, and outstanding chunks; requested limits are upper
    bounds. A None or zero ``max_inflight`` selects the planner's default.
    This limits temporary work, but does not bound images already retained
    by the input sequence or results retained by the caller. If only one
    worker is selected, process frames individually in the calling process.

    Yields
    ------
    (start_index, frames_chunk, results_chunk)
        frames_chunk is the input frames of that chunk (held temporarily on
        the main side for live preview), results_chunk is the corresponding
        list of DICResult.

    Notes
    -----
    ``update_reference=True``, ``adaptive_reference=True`` or
    ``fixed_reference_carryover=True`` raises ValueError because frames
    have a serial dependency.
    If ``is_cancelled()`` returns True, stop submitting and yielding work.
    Pending futures are cancelled where possible. When available,
    terminate_workers() requests termination of running workers; otherwise
    pool shutdown waits for them. A shared stop event also lets workers
    stop between rematch points and before starting another frame.
    ``status_cb(text)``, if given, reports what is being prepared before the
    first frame finishes (starting each worker process, computing the first
    frames) and the start of worker shutdown. ``frames_done_cb(count)``, if
    given, receives the number of frames the workers have finished in any
    order, while the caller waits for the next chunk in input order, so
    progress moves before a whole chunk returns. Worker exceptions propagate
    to the caller.
    """
    if (params.update_reference or params.adaptive_reference
            or params.fixed_reference_carryover):
        raise ValueError(
            tr("iter_chunk_results は固定参照専用です。"
               "update_reference/adaptive_reference/fixed_reference_carryover "
               "は並列化できません。")
        )
    n_procs = max(1, int(n_procs or _auto_procs()))
    chunk = max(1, int(chunk))
    # Cap workers by the number of chunks when the frame count is known
    # up front (frame_iter supports len(), e.g. a list rather than a bare
    # generator) -- spawning more processes than there is work to hand them
    # only adds idle spawn/teardown overhead.
    try:
        total_frames = len(frame_iter)  # type: ignore[arg-type]
    except TypeError:
        total_frames = None
    if total_frames == 0:
        return
    if total_frames is not None:
        total_chunks = max(1, -(-total_frames // chunk))  # ceil division
        n_procs = max(1, min(n_procs, total_chunks))
    frame_iter = iter(frame_iter)
    first_frame = next(frame_iter, None)
    if first_frame is None:
        return
    frame_iter = itertools.chain((first_frame,), frame_iter)
    # Tracking has a temporal dependency; DIC does not. Prepare the same
    # search centres in the parent for every worker, including memory-driven
    # sequential execution. Callers with skipped source frames provide a
    # continuous-source prepass instead of tracking only submitted frames.
    motion_iter = (iter(global_motion_transforms)
                   if global_motion_transforms is not None else None)
    motion_tracker = None
    if params.global_motion_comp and motion_iter is None:
        from src.core.global_motion import GlobalMotionTracker
        motion_tracker = GlobalMotionTracker(ref, roi, params=params)

    def frame_motion(frame):
        if motion_iter is not None:
            try:
                return next(motion_iter)
            except StopIteration as exc:
                raise ValueError("Missing global motion transform for an analysis frame") from exc
        return motion_tracker.update(frame) if motion_tracker is not None else None
    from src.core.hardware import (
        icgn_reference_cache_bytes, icgn_reference_cache_limit_bytes,
        plan_frame_memory,
    )
    height, width = ref.shape[:2]
    rx, ry, rw, rh = roi if roi else (0, 0, width, height)
    half = params.subset_size // 2
    step = max(1, int(params.step_size))
    rows = len(range(max(half, ry + half), min(height - half, ry + rh - half), step))
    cols = len(range(max(half, rx + half), min(width - half, rx + rw - half), step))
    grid_points = rows * cols
    cache_bytes = 0
    if params.method == "TplMatch" and params.subpixel_method == "icgn":
        # Per-subset xi/eta, six (quadratic: twelve) steepest-descent channels,
        # centred template, inverse Hessian, plus tuple/array management overhead.
        estimated_cache = icgn_reference_cache_bytes(
            grid_points, params.subset_size, str(getattr(params, "icgn_shape", "affine")))
        if estimated_cache <= icgn_reference_cache_limit_bytes():
            cache_bytes = estimated_cache
    if np.asarray(first_frame).dtype == np.uint8:
        # Preserve the existing allowance for uint8 colour input and a
        # separately prepared grayscale reference.
        frame_bytes = max(int(ref.nbytes), height * width * 4 * ref.dtype.itemsize)
    else:
        frame_bytes = max(int(ref.nbytes), int(np.asarray(first_frame).nbytes))
    plan = plan_frame_memory(
        frame_bytes=frame_bytes,
        pixels=height * width, grid_points=grid_points,
        requested_workers=n_procs, chunk=chunk,
        max_inflight=0 if max_inflight is None else int(max_inflight),
        reference_cache_bytes=cache_bytes,
        **({"memory_budget_bytes": memory_budget_bytes}
           if memory_budget_bytes is not None else {}),
    )
    requested_workers = min(64, n_procs)
    worker_ceiling = (requested_workers if max_inflight is None or max_inflight <= 0
                      else min(requested_workers, max_inflight))
    windows_cap = 61 if os.name == "nt" else 64
    recorded_requested = min(worker_ceiling, windows_cap)
    recorded_planned = min(plan.workers, windows_cap)
    # Report reductions against the counts that the platform can actually run.
    if recorded_planned >= recorded_requested:
        reduction_reason = "none"
    elif plan.available_bytes <= 0:
        reduction_reason = "memory_unknown"
    else:
        reduction_reason = "memory"
    plan_info = {
        "schema_version": 1,
        "mode": "process" if plan.workers >= 2 else "sequential",
        "requested_workers": recorded_requested,
        "planned_workers": recorded_planned,
        "chunk": plan.chunk,
        "max_inflight": plan.max_inflight,
        "reduction_reason": reduction_reason,
        "available_bytes": plan.available_bytes,
        "budget_bytes": plan.budget_bytes,
        "estimated_bytes": plan.estimated_bytes,
        "frame_bytes": frame_bytes,
        "frame_dtype": str(np.asarray(first_frame).dtype),
        "fallback_to_sequential": False,
    }
    if plan_cb is not None:
        plan_cb(dict(plan_info))
    logger.info(
        "frame parallel plan: requested=%d planned=%d chunk=%d inflight=%d "
        "reason=%s available=%d budget=%d frame_bytes=%d dtype=%s",
        plan_info["requested_workers"], plan_info["planned_workers"],
        plan_info["chunk"], plan_info["max_inflight"], plan_info["reduction_reason"],
        plan_info["available_bytes"], plan_info["budget_bytes"],
        plan_info["frame_bytes"], plan_info["frame_dtype"],
    )
    # The worker count is shown by the caller; the screen reports what is
    # being prepared instead of the reason for a reduction (the reason is in
    # the plan and the log above).
    if plan.workers == 1:
        if status_cb is not None:
            status_cb(tr("最初のフレームを計算中…"))
        engine = DICEngine(replace(params, n_workers=1, use_gpu=False))
        try:
            set_cancel = getattr(engine, "set_cancellation_check", None)
            if callable(set_cancel):
                set_cancel(is_cancelled)

            engine.set_reference_image(ref, roi)
            for index, frame in enumerate(frame_iter):
                if is_cancelled is not None and is_cancelled():
                    break
                motion = frame_motion(frame)
                result = engine.process_frame(frame, **(
                    {"global_motion_transform": motion} if motion is not None else {}))
                if is_cancelled is not None and is_cancelled():
                    break
                yield index, [frame], [result]
        finally:
            engine.close()
        return
    n_procs, chunk, max_inflight = plan.workers, plan.chunk, plan.max_inflight
    if os.name == "nt":
        n_procs = min(n_procs, 61)
    src = _chunked(frame_iter, chunk)

    from collections import deque
    # Pass the same-context Event only at worker creation, not per task.
    # No manager process is needed, and normal pool shutdown reaps workers.
    context = multiprocessing.get_context()
    cancel_event = context.Event()
    done_counter = context.Value("q", 0)
    with ProcessPoolExecutor(max_workers=n_procs,
                             initializer=_init_worker,
                             initargs=(ref, roi, params, cancel_event,
                                       done_counter)) as ex:
        window: "deque" = deque()
        # Give every planned worker a chunk at once, then add two slots per
        # completed chunk up to the memory plan's limit (which covers these
        # chunks). Starting with fewer chunks left workers idle until the
        # first chunk returned. The deque preserves input order even when
        # workers finish out of order.
        inflight_cap = min(n_procs, max_inflight)
        submitted = 0
        reported_done = 0

        def _report_done() -> None:
            nonlocal reported_done
            if frames_done_cb is None:
                return
            done = int(done_counter.value)
            if done > reported_done:
                reported_done = done
                frames_done_cb(done)

        def _fill() -> None:
            nonlocal submitted
            while len(window) < inflight_cap:
                if is_cancelled is not None and is_cancelled():
                    return
                try:
                    start, frames = next(src)
                except StopIteration:
                    return
                if submitted < n_procs:
                    # The executor starts one worker process per submission
                    # until all are running, and each start blocks for a
                    # moment (seconds when memory is short), so frames the
                    # running workers finished are reported in between.
                    _report_done()
                    if status_cb is not None and reported_done == 0:
                        status_cb(tr("計算用のプロセスを起動中（{i}/{n}）").format(
                            i=submitted + 1, n=n_procs))
                submitted += 1
                payload = (start, frames)
                if motion_iter is not None or motion_tracker is not None:
                    motions = []
                    for frame in frames:
                        if is_cancelled is not None and is_cancelled():
                            return
                        motions.append(frame_motion(frame))
                    payload = (start, frames, motions)
                window.append((start, frames, ex.submit(_process_chunk, payload)))

        cancelled = False
        completed = False
        try:
            _fill()
            _report_done()
            if status_cb is not None and window and reported_done == 0:
                status_cb(tr("最初のフレームを計算中…"))
            while window:
                if is_cancelled is not None and is_cancelled():
                    cancelled = True
                    break
                start, frames, fut = window.popleft()
                while True:
                    if is_cancelled is not None and is_cancelled():
                        cancelled = True
                        fut.cancel()
                        break
                    try:
                        _start, results = fut.result(timeout=0.2)
                        break
                    except TimeoutError:
                        _report_done()
                        if fut.done():
                            # Completion can race with the timeout. Fetch once
                            # without a timeout; propagate a task's own exception.
                            _start, results = fut.result()
                            break
                        continue
                if cancelled or (is_cancelled is not None and is_cancelled()):
                    cancelled = True
                    break
                yield start, frames, results
                inflight_cap = min(inflight_cap + 2, max_inflight)
                _fill()
            completed = not cancelled
        finally:
            if status_cb is not None:
                status_cb(tr("ワーカーを終了中…"))
            if not completed:
                cancel_event.set()
                # Cancellation, worker/input errors, and generator.close() all
                # reclaim queued work before releasing the batch owner.
                for _s, _f, pending in window:
                    pending.cancel()
                terminate = getattr(ex, "terminate_workers", None)
                if callable(terminate):
                    terminate()



def should_use_parallel(
    params: DICParameters,
    n_frames: int,
    min_frames: int = 96,
    *,
    execution_backend: str = "cpu",
) -> bool:
    """Return whether to consider CPU frame parallelism for this sequence.

    Require a fixed reference, at least ``min_frames`` images (default 96),
    and at least four reported logical processors. This scheduling heuristic
    does not predict speedup; the memory planner may still select sequential
    execution. A GPU execution plan returns False because the external GPU
    worker processes the sequence through a separate execution path.
    """
    if execution_backend not in ("cpu", "gpu"):
        raise ValueError(
            tr("execution_backend は 'cpu' または 'gpu' が必要です。")
        )
    if execution_backend == "gpu":
        return False
    return (
        not params.update_reference
        and not params.adaptive_reference
        # Each image starts from the previous image's solution.
        and not params.fixed_reference_carryover
        and n_frames >= min_frames
        and (os.cpu_count() or 1) >= 4
    )
