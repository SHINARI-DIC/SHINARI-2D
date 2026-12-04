"""Persistent CPU point workers; reference decisions remain in the parent.

One pipe belongs to one fixed interleaved point shard.  Each frame, the current
image and its already prepared coefficients cross the pipe; sequential
reference also sends the previous reference image and the template and search
point coordinates.  Adaptive templates cross it initially and when the parent
replaces them.  Carry-over sends the fixed reference image, every point's
start and search centre; each worker keeps the reference invariants of its own
points.  This module
does not choose a worker count, advance a reference, or retry an image sequence.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time
import traceback
import uuid
from typing import Any, Callable

from src.i18n import tr


class CPUPointExecutionError(RuntimeError):
    """The complete point batch was not obtained; parent state is uncommitted."""


class CPUPointCancelled(InterruptedError):
    """A partial point batch must be discarded, never retried after a stop."""


_SPAWN_ENV_LOCK = threading.Lock()
_NATIVE_THREAD_ENV = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
)


def _point_worker(connection, cancel) -> None:
    """Spawn-safe entry point; imported numerical kernels stay unchanged."""
    limiter = None
    try:
        import cv2
        from .dic_engine import (
            _match_adaptive_point, _match_carryover_point, _match_sequential_point,
        )

        cv2.setNumThreads(1)
        native_pools = []
        try:
            from threadpoolctl import threadpool_info, threadpool_limits
            limiter = threadpool_limits(limits=1)
            native_pools = [
                {"internal_api": item.get("internal_api"),
                 "num_threads": item.get("num_threads")}
                for item in threadpool_info()
            ]
        except ImportError:
            # Native libraries also inherit their limits before being imported.
            pass
        connection.send({"ready": True, "pid": os.getpid(),
                         "opencv_threads": cv2.getNumThreads(),
                         "native_pools": native_pools})
        analysis = None
        point_ids = ()
        previous_frame = -1
        previous_generation = -1
        templates: dict[int, Any] = {}
        precomputed: dict[int, Any] = {}
        # Carry-over keeps one reference for the whole analysis.
        carry_precomputed: dict[int, Any] = {}
        while True:
            request = connection.recv()
            if request["operation"] == "close":
                return
            if request["operation"] != "frame":
                raise ValueError("Unexpected CPU point worker operation")
            token = tuple(request["token"])
            if analysis is None:
                analysis = token[0]
                point_ids = tuple(request["point_ids"])
            if (token[0] != analysis or token[1] != previous_frame + 1
                    or token[2] < previous_generation
                    or tuple(request["point_ids"]) != point_ids):
                raise ValueError("Stale CPU point frame, generation, or shard")
            for index, template in request["template_updates"]:
                if index not in point_ids:
                    raise ValueError("Adaptive template belongs to another shard")
                templates[index] = template
                precomputed[index] = None
            context = request["context"]
            if request["mode"] == "adaptive":
                context["a_tmpl"] = templates
                context["a_precomp"] = precomputed
                context["a_peak_self"] = None
                function = _match_adaptive_point
            elif request["mode"] == "sequential":
                function = _match_sequential_point
            elif request["mode"] == "carryover":
                context["icgn_pre"] = None
                context["precomp_cache"] = carry_precomputed
                function = _match_carryover_point
            else:
                raise ValueError("Unsupported CPU point reference mode")
            started = time.perf_counter()
            rows = []
            for index in point_ids:
                if cancel.is_set():
                    connection.send({"cancelled": True})
                    return
                row = function(index, context)
                # Adaptive (i, None) rows still advance failure counters in the
                # parent. Sequential None has the established skipped-row meaning.
                if row is not None:
                    rows.append(row)
            connection.send({
                "token": token, "point_ids": point_ids, "rows": rows,
                "compute_seconds": time.perf_counter() - started,
            })
            previous_frame, previous_generation = token[1:]
    except EOFError:
        return
    except BaseException:
        try:
            connection.send({"error": traceback.format_exc()})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if limiter is not None:
            limiter.restore_original_limits()
        connection.close()


class CPUPointExecutor:
    """Own fixed workers and validate complete results before returning them."""

    START_TIMEOUT_SECONDS = 90.0
    FRAME_TIMEOUT_SECONDS = 300.0

    def __init__(self, workers: int, point_count: int, *,
                 is_cancelled: Callable[[], bool] | None = None) -> None:
        self.workers = min(max(1, int(workers)), max(1, int(point_count)))
        self.point_count = int(point_count)
        self.is_cancelled = is_cancelled
        self._ctx = mp.get_context("spawn")
        self._cancel = self._ctx.Event()
        self._children = []
        self._pipes = []
        self._closed = False
        self._analysis = uuid.uuid4().hex
        self._frame = 0
        self._generation = 0
        self._previous_templates = None
        self._record = {
            "worker_pids": [], "worker_native_threads": [],
            "startup_seconds": 0.0, "completed_frames": 0,
            "transferred_templates": 0, "transport": "ordinary_arrays",
            "closed": False,
        }

    @property
    def execution_record(self) -> dict[str, Any]:
        from copy import deepcopy
        return deepcopy(self._record)

    def _check_cancelled(self) -> None:
        if self._cancel.is_set() or (
                self.is_cancelled is not None and self.is_cancelled()):
            self._cancel.set()
            raise CPUPointCancelled(tr("停止されました"))

    def _receive(self, index: int, timeout: float) -> dict[str, Any]:
        pipe, child = self._pipes[index], self._children[index]
        deadline = time.monotonic() + timeout
        while True:
            self._check_cancelled()
            if pipe.poll(0.05):
                response = pipe.recv()
                break
            if not child.is_alive():
                raise CPUPointExecutionError(
                    f"CPU point worker {child.pid} exited with {child.exitcode}")
            if time.monotonic() >= deadline:
                raise CPUPointExecutionError("CPU point worker response timed out")
        if response.get("cancelled"):
            raise CPUPointCancelled(tr("停止されました"))
        if "error" in response:
            raise CPUPointExecutionError(response["error"])
        return response

    def start(self) -> None:
        if self._closed:
            raise CPUPointExecutionError("CPU point executor is closed")
        if self._children:
            return
        started = time.perf_counter()
        try:
            self._check_cancelled()
            # A library may be imported while the spawn bootstrap loads the
            # main module, before _point_worker starts. Limit it in the inherited
            # environment and restore every parent value immediately afterwards.
            with _SPAWN_ENV_LOCK:
                previous = {key: os.environ.get(key) for key in _NATIVE_THREAD_ENV}
                try:
                    for key in _NATIVE_THREAD_ENV:
                        os.environ[key] = "1"
                    for _ in range(self.workers):
                        parent, child = self._ctx.Pipe(duplex=True)
                        process = self._ctx.Process(
                            target=_point_worker, args=(child, self._cancel),
                            daemon=False)
                        try:
                            process.start()
                        except BaseException:
                            parent.close()
                            child.close()
                            raise
                        child.close()
                        self._pipes.append(parent)
                        self._children.append(process)
                finally:
                    for key, value in previous.items():
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = value
            ready = [self._receive(i, self.START_TIMEOUT_SECONDS)
                     for i in range(self.workers)]
            if not all(item.get("ready") for item in ready):
                raise CPUPointExecutionError("Unexpected CPU point startup response")
            self._record.update({
                "worker_pids": [item["pid"] for item in ready],
                "worker_native_threads": ready,
                "startup_seconds": time.perf_counter() - started,
            })
        except CPUPointCancelled:
            self.close()
            raise
        except Exception as exc:
            self.close()
            if isinstance(exc, CPUPointExecutionError):
                raise
            raise CPUPointExecutionError("CPU point workers could not start") from exc

    def match(self, mode: str, context: dict[str, Any]) -> list:
        """Return one complete ordered frame or raise without parent updates."""
        try:
            if self._closed:
                raise CPUPointExecutionError("CPU point executor is closed")
            self.start()
            self._check_cancelled()
            n = self.point_count
            updates = [[] for _ in range(self.workers)]
            update_count = 0
            if mode == "adaptive":
                templates = context["a_tmpl"]
                if len(templates) != n:
                    raise CPUPointExecutionError("Adaptive point count changed")
                previous = self._previous_templates or [None] * n
                for index, template in enumerate(templates):
                    if template is not previous[index]:
                        updates[index % self.workers].append((index, template))
                        update_count += 1
            elif mode not in ("sequential", "carryover"):
                raise CPUPointExecutionError("Unsupported CPU point reference mode")
            if update_count or mode == "sequential":
                self._generation += 1
            # The parent's invariant cache stays in the parent; carry-over
            # workers keep their own for the unchanged reference.
            frame_context = {
                key: value for key, value in context.items()
                if key not in ("a_tmpl", "a_precomp", "a_peak_self", "icgn_pre")
            }
            token = (self._analysis, self._frame, self._generation)
            send_started = time.perf_counter()
            for shard, pipe in enumerate(self._pipes):
                self._check_cancelled()
                pipe.send({
                    "operation": "frame", "mode": mode, "token": token,
                    "point_ids": tuple(range(shard, n, self.workers)),
                    "template_updates": updates[shard], "context": frame_context,
                })
            sent = time.perf_counter() - send_started
            responses = [self._receive(i, self.FRAME_TIMEOUT_SECONDS)
                         for i in range(self.workers)]
            self._check_cancelled()
            rows = []
            for shard, response in enumerate(responses):
                expected = tuple(range(shard, n, self.workers))
                if (tuple(response.get("token", ())) != token
                        or tuple(response.get("point_ids", ())) != expected):
                    raise CPUPointExecutionError("Incomplete or stale CPU point batch")
                output = response["rows"]
                indices = tuple(row[0] for row in output)
                if mode in ("adaptive", "carryover") and indices != expected:
                    raise CPUPointExecutionError("Adaptive points were omitted or reordered")
                width = {"adaptive": 2, "carryover": 11}.get(mode, 6)
                if mode == "carryover":
                    # A quadratic IC-GN appends its six second derivatives
                    # (dic_engine._carry_row_tail).
                    from .dic_engine import _carry_row_tail
                    width += len(_carry_row_tail(context))
                if (len(set(indices)) != len(indices)
                        or not set(indices).issubset(expected)
                        or any(len(row) != width for row in output)):
                    raise CPUPointExecutionError("Invalid CPU point output rows")
                if mode == "adaptive" and any(
                        row[1] is not None and len(row[1]) != 4 for row in output):
                    raise CPUPointExecutionError("Invalid adaptive point output")
                rows.extend(output)
            rows.sort(key=lambda row: row[0])
            if mode == "adaptive":
                self._previous_templates = list(context["a_tmpl"])
            self._frame += 1
            self._record.update({
                "completed_frames": self._frame,
                "transferred_templates": self._record["transferred_templates"] + update_count,
                "last_send_seconds": sent,
                "last_worker_seconds": [item["compute_seconds"] for item in responses],
            })
            return rows
        except CPUPointCancelled:
            self.close()
            raise
        except Exception as exc:
            self.close()
            if isinstance(exc, CPUPointExecutionError):
                raise
            raise CPUPointExecutionError("CPU point batch did not complete") from exc

    def close(self) -> None:
        """Bound shutdown time across the whole pool, then release pipe handles."""
        if self._closed:
            return
        self._closed = True
        self._cancel.set()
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
            if not child.is_alive():
                child.close()
        for pipe in self._pipes:
            pipe.close()
        self._record["closed"] = True
