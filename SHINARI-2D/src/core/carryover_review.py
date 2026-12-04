"""Processes for the CPU re-solves of the GPU carry-over review.

With a GPU provider, the carry-over route (OpenCVBackend._match_carryover)
receives every point's match from the GPU worker and reviews the matches on the
CPU: the neighbour-seeded retry rounds and the neighbour check solve the few
points they withdraw or question with OpenCVBackend._icgn_seed_retry_one. Each
call is a few to a few dozen points of about 2 ms each; Python threads would
not run them in parallel. This pool runs the same function in spawn processes.

* Start: at most once per reference (``start``, then ``ready``). A thread
  spawns the processes (about 0.1 s each on Windows); each receives the
  preprocessed reference image and the subset size once, maps one
  shared-memory block for the current image's B-spline coefficients and imports
  the engine and SciPy (about 1 s). Nothing waits for them: the engine solves
  calls itself until ``ready`` reports every process ready.
* Calls: ``solve(jobs, coefficients, frame)``. The parent writes an image's
  coefficients into the block once (the same array object is not written
  again) and sends each process its jobs: point i goes to process
  i % workers, which keeps that point's reference invariants
  (_icgn_precompute_at) for later images. Results return in job order.
* Every job runs the engine's own _icgn_seed_retry_one on the same inputs as in
  the parent (the same reference image, the same coefficient bytes, the same
  seed), so the results do not depend on the number of processes or on whether
  a call is solved here or in the parent.
* Stop and failure: a stop request (``is_cancelled``) sets a shared event, stops
  waiting and raises CPUPointCancelled; a process that exits, reports an error
  or times out raises CarryoverReviewError, and the engine then solves the call
  itself. Both close the pool: the processes are asked to close, then
  terminated and killed within a few seconds, and the shared memory is
  released. The processes are daemonic, so an interpreter exit without close()
  terminates them too, and a process whose parent has gone ends at its next
  pipe read.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time
import traceback
from multiprocessing import connection as mp_connection
from multiprocessing import shared_memory
from typing import Any, Callable, Sequence

import numpy as np

from src.i18n import tr

from .cpu_point_execution import CPUPointCancelled


# Never more processes than this; the review solves a few dozen points.
MAX_REVIEW_PROCESSES = 8
# Memory allowance of one process before its reference copy: interpreter,
# NumPy, SciPy, OpenCV and the engine module (point processes measured about
# 100 MiB each; cpu_point_policy reserves 256 MiB) and its invariants cache.
REVIEW_PROCESS_BASE_BYTES = 256 * 1024 ** 2


class CarryoverReviewError(RuntimeError):
    """The processes returned no complete result; the caller may solve the jobs itself."""


def plan_review_workers(params, image_shape, *, image_itemsize: int = 4,
                        worker_limit: int | None = None,
                        memory_budget_bytes: int | None = None) -> tuple[int, str]:
    """Return ``(processes, reason)`` for the review of one GPU carry-over analysis.

    At most MAX_REVIEW_PROCESSES and one less than the logical processors,
    within the standalone CPU budget, the user's point-worker count
    (``n_workers``, or SHINARI_SUBSET_WORKERS when it is automatic) and the
    available memory. Fewer than two processes means none: the engine solves
    the review itself.
    """
    from src.core.cpu_point_policy import standalone_cpu_budget

    logical = os.cpu_count() or 1
    limit = min(MAX_REVIEW_PROCESSES, logical - 1)
    requested = int(getattr(params, "n_workers", 0) or 0)
    if requested > 0:
        limit = min(limit, requested)
    else:
        try:
            environment = int(os.environ.get("SHINARI_SUBSET_WORKERS", "0"))
        except (TypeError, ValueError):
            environment = 0
        if environment > 0:
            limit = min(limit, environment)
    budget = standalone_cpu_budget()
    limit = min(limit, int(budget["worker_limit"]))
    if worker_limit is not None:
        limit = min(limit, max(1, int(worker_limit)))
    if limit < 2:
        return 0, "cpu_budget"
    memory = int(budget["memory_budget_bytes"])
    if memory_budget_bytes is not None:
        memory = min(memory, max(0, int(memory_budget_bytes)))
    pixels = max(0, int(image_shape[0])) * max(0, int(image_shape[1]))
    per_process = REVIEW_PROCESS_BASE_BYTES + pixels * max(1, int(image_itemsize))
    shared = pixels * 8
    for workers in range(limit, 1, -1):
        if workers * per_process + shared <= memory:
            return workers, "review_processes"
    return 0, "memory_budget"


def _review_process(conn, cancel, reference, subset_size, shm_name, shape) -> None:
    """Spawn entry point: solve review jobs until close or a broken pipe."""
    shm = None
    coefficients = None
    try:
        from .dic_engine import OpenCVBackend, icgn_settings_shape
        # _icgn_refine imports it at its first call; import it before "ready".
        import scipy.ndimage  # noqa: F401

        shm = shared_memory.SharedMemory(name=shm_name)
        coefficients = np.ndarray(shape, dtype=np.float64, buffer=shm.buf)
        coefficients.flags.writeable = False
        invariants: dict[tuple[int, int, str], Any] = {}
        conn.send({"ready": True, "pid": os.getpid()})
        while True:
            request = conn.recv()
            operation = request.get("operation")
            if operation == "close":
                return
            if operation != "solve":
                raise ValueError("Unexpected carry-over review operation")
            half, height, width, icgn, max_dev = request["frame"]
            shape_function = icgn_settings_shape(icgn)
            results = []
            for position, (i, tpx, tpy, seed_x, seed_y, seed) in request["jobs"]:
                if cancel.is_set():
                    conn.send({"cancelled": True})
                    return
                key = (int(round(float(tpx))), int(round(float(tpy))), shape_function)
                if key not in invariants:
                    invariants[key] = OpenCVBackend._icgn_precompute_at(
                        reference, key[0], key[1], subset_size,
                        *(() if shape_function == "affine" else (shape_function,)))
                precomp = invariants[key]
                results.append((position, None if precomp is None else
                                OpenCVBackend._icgn_seed_retry_one(
                                    i, tpx, tpy, seed_x, seed_y, seed, coefficients,
                                    half, height, width, icgn, precomp,
                                    max_dev=max_dev)))
            conn.send({"call": request["call"], "results": results})
    except (EOFError, BrokenPipeError):
        return
    except BaseException:
        try:
            conn.send({"error": traceback.format_exc()})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        coefficients = None
        if shm is not None:
            try:
                shm.close()
            except BufferError:
                pass
        conn.close()


class CarryoverReviewPool:
    """Own the review processes of one reference; see the module description."""

    START_TIMEOUT_SECONDS = 90.0
    CALL_TIMEOUT_SECONDS = 300.0
    POLL_SECONDS = 0.05

    def __init__(self, workers: int, reference: np.ndarray, subset_size: int, *,
                 is_cancelled: Callable[[], bool] | None = None) -> None:
        self.workers = max(1, int(workers))
        self._reference = np.ascontiguousarray(reference)
        self._shape = tuple(int(value) for value in self._reference.shape[:2])
        self._subset_size = int(subset_size)
        self._is_cancelled = is_cancelled
        self._ctx = mp.get_context("spawn")
        self._lock = threading.RLock()
        self._cancel = None
        self._children: list = []
        self._pipes: list = []
        self._ready: set[int] = set()
        self._starter = None
        self._start_error = None
        self._shm = None
        self._view = None
        self._written = None
        self._call = 0
        self._started_at = None
        self._closed = False
        self._record: dict[str, Any] = {
            "workers": self.workers, "worker_pids": [], "startup_seconds": None,
            "process_calls": 0, "closed": False,
        }

    @property
    def execution_record(self) -> dict[str, Any]:
        record = dict(self._record)
        record["worker_pids"] = list(record["worker_pids"])
        return record

    @property
    def children(self) -> tuple:
        """The processes (for checks that none is left)."""
        return tuple(self._children)

    def start(self) -> None:
        """Begin spawning the processes in a thread; never waits for them."""
        with self._lock:
            if self._closed:
                raise CarryoverReviewError("carry-over review processes are closed")
            if self._starter is not None:
                return
            self._started_at = time.perf_counter()
            try:
                self._cancel = self._ctx.Event()
                nbytes = max(1, int(np.prod(self._shape)) * 8)
                self._shm = shared_memory.SharedMemory(create=True, size=nbytes)
                self._view = np.ndarray(self._shape, dtype=np.float64, buffer=self._shm.buf)
                self._starter = threading.Thread(
                    target=self._spawn, name="shinari-carryover-review-start", daemon=True)
                self._starter.start()
            except BaseException as exc:
                self.close()
                if isinstance(exc, Exception) and not isinstance(exc, CarryoverReviewError):
                    raise CarryoverReviewError("carry-over review processes could not start") from exc
                raise

    def _spawn(self) -> None:
        """Start the processes one by one (about 0.1 s each on Windows)."""
        try:
            for _ in range(self.workers):
                with self._lock:
                    if self._closed:
                        return
                    parent, child = self._ctx.Pipe(duplex=True)
                    process = self._ctx.Process(
                        target=_review_process,
                        args=(child, self._cancel, self._reference, self._subset_size,
                              self._shm.name, self._shape),
                        name="shinari-carryover-review", daemon=True)
                    try:
                        process.start()
                    except BaseException:
                        parent.close()
                        child.close()
                        raise
                    child.close()
                    self._pipes.append(parent)
                    self._children.append(process)
        except BaseException as exc:  # reported by ready()
            self._start_error = exc

    def ready(self) -> bool:
        """Whether every process has started; never waits. Raises on a failed start."""
        with self._lock:
            if self._closed or self._starter is None:
                raise CarryoverReviewError("carry-over review processes are not running")
            if len(self._ready) == self.workers:
                return True
            try:
                if self._start_error is not None:
                    raise CarryoverReviewError(
                        "carry-over review processes could not start") from self._start_error
                for index, (pipe, child) in enumerate(zip(self._pipes, self._children)):
                    if index in self._ready:
                        continue
                    if pipe.poll():
                        response = pipe.recv()
                        if "error" in response or not response.get("ready"):
                            raise CarryoverReviewError(
                                response.get("error", "unexpected carry-over review start"))
                        self._ready.add(index)
                        self._record["worker_pids"].append(int(response["pid"]))
                    elif not child.is_alive():
                        raise CarryoverReviewError(
                            f"carry-over review process {child.pid} exited with {child.exitcode}")
                if (len(self._ready) < self.workers and time.perf_counter()
                        - self._started_at > self.START_TIMEOUT_SECONDS):
                    raise CarryoverReviewError("carry-over review processes did not start in time")
            except BaseException:
                self.close()
                raise
            if len(self._ready) == self.workers:
                self._record["startup_seconds"] = time.perf_counter() - self._started_at
                return True
            return False

    def _check_cancelled(self) -> None:
        stop = self._cancel is not None and self._cancel.is_set()
        if not stop and self._is_cancelled is not None:
            try:
                stop = bool(self._is_cancelled())
            except BaseException:
                stop = True
        if stop:
            if self._cancel is not None:
                self._cancel.set()
            raise CPUPointCancelled(tr("停止されました"))

    def solve(self, jobs: Sequence[tuple], coefficients: np.ndarray, frame: tuple) -> list:
        """Solve ``(i, tpx, tpy, seed_x, seed_y, seed)`` jobs; results in job order.

        ``frame`` is ``(half, height, width, icgn, max_dev)`` of
        _icgn_seed_retry_one. Raises CPUPointCancelled after a stop request
        and CarryoverReviewError without a complete result; both close the pool.
        """
        with self._lock:
            try:
                if not self.ready():
                    raise CarryoverReviewError("carry-over review processes are not ready")
                self._check_cancelled()
                coefficients = np.asarray(coefficients)
                if coefficients.dtype != np.float64 or coefficients.shape != self._shape:
                    raise CarryoverReviewError("coefficients differ from the reference image")
                if self._written is not coefficients:
                    np.copyto(self._view, coefficients, casting="no")
                    self._written = coefficients
                self._call += 1
                parts: list[list] = [[] for _ in range(self.workers)]
                for position, job in enumerate(jobs):
                    parts[int(job[0]) % self.workers].append((position, job))
                pending = {}
                for index, part in enumerate(parts):
                    if part:
                        self._pipes[index].send({"operation": "solve", "call": self._call,
                                                 "frame": frame, "jobs": part})
                        pending[index] = [position for position, _job in part]
                results = [None] * len(jobs)
                deadline = time.monotonic() + self.CALL_TIMEOUT_SECONDS
                while pending:
                    self._check_cancelled()
                    if time.monotonic() > deadline:
                        raise CarryoverReviewError("carry-over review processes timed out")
                    waiting = {}
                    for index in pending:
                        waiting[self._pipes[index]] = index
                        waiting[self._children[index].sentinel] = index
                    for item in mp_connection.wait(list(waiting), timeout=self.POLL_SECONDS):
                        index = waiting[item]
                        if index not in pending:
                            continue
                        pipe = self._pipes[index]
                        if not pipe.poll():
                            child = self._children[index]
                            raise CarryoverReviewError(
                                f"carry-over review process {child.pid} exited with {child.exitcode}")
                        response = pipe.recv()
                        if response.get("cancelled"):
                            self._check_cancelled()
                            raise CarryoverReviewError("carry-over review process stopped")
                        if "error" in response:
                            raise CarryoverReviewError(response["error"])
                        output = response.get("results")
                        if (response.get("call") != self._call or not isinstance(output, list)
                                or [position for position, _value in output] != pending[index]):
                            raise CarryoverReviewError("incomplete carry-over review result")
                        for position, value in output:
                            results[position] = value
                        del pending[index]
                self._record["process_calls"] += 1
                return results
            except BaseException as exc:
                self.close()
                if isinstance(exc, Exception) and not isinstance(exc, CarryoverReviewError) \
                        and type(exc).__name__ != "CPUPointCancelled":
                    raise CarryoverReviewError("carry-over review call failed") from exc
                raise

    def close(self) -> None:
        """Stop the processes within a few seconds and release the shared memory."""
        if self._cancel is not None:
            self._cancel.set()
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for pipe in self._pipes:
                try:
                    pipe.send({"operation": "close"})
                except (BrokenPipeError, EOFError, OSError):
                    pass
            deadline = time.monotonic() + 2.0
            for child in self._children:
                child.join(timeout=max(0.0, deadline - time.monotonic()))
            for child in self._children:
                if child.is_alive():
                    child.terminate()
            deadline = time.monotonic() + 2.0
            for child in self._children:
                child.join(timeout=max(0.0, deadline - time.monotonic()))
                if child.is_alive():
                    child.kill()
                    child.join(timeout=1.0)
            for pipe in self._pipes:
                try:
                    pipe.close()
                except OSError:
                    pass
            self._view = None
            self._written = None
            if self._shm is not None:
                try:
                    self._shm.close()
                finally:
                    try:
                        self._shm.unlink()
                    except FileNotFoundError:
                        pass
                self._shm = None
            self._record["closed"] = True
            self._record["exit_codes"] = [child.exitcode for child in self._children]

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
