"""Two physical CUDA reference slots per point; stage, fence, then publish.

Uses the existing fused preparation operations and IC-GN reference kernel
(the quadratic one, with 144 inverse-Hessian values per slot, for
``shape="quadratic"``). The session owns the state transition and never
writes a live slot.
"""
from __future__ import annotations

from typing import Any

import numpy as np


class CupySlotStore:
    """Owns 2*N rows. Only the stateful session calls stage/fence."""
    def __init__(self, point_count: int, subset_size: int, *, device_id: int = 0, prepare_icgn: bool = True,
                 shape: str = "affine"):
        if type(point_count) is not int or not 0 < 2 * point_count <= np.iinfo(np.int32).max:
            raise ValueError("invalid point count")
        if type(subset_size) is not int or subset_size < 3 or subset_size % 2 != 1:
            raise ValueError("invalid subset size")
        if shape not in ("affine", "quadratic"):
            raise ValueError("invalid IC-GN shape function")
        from . import icgn_backend as backend
        import cupy as cp
        self.shape = shape
        # Row-major inverse Hessian values per slot: 36 affine, 144 quadratic.
        self.hinv_width = 144 if shape == "quadratic" else 36
        self.cp = cp
        self.device = cp.cuda.Device(device_id)
        self.pool = cp.cuda.MemoryPool()
        with self.device:
            self.stream = cp.cuda.Stream(non_blocking=True)
        self.n, self.ss = point_count, subset_size
        self.capacity, self.pixels = 2 * point_count, subset_size ** 2
        self.prepare_icgn = prepare_icgn
        self._closed = False
        self._pending: Any = None
        self.host_norm = np.zeros(self.capacity, dtype=np.float64)
        self.host_status = np.full(self.capacity, backend.STATUS_REFERENCE_SINGULAR, dtype=np.uint8)
        self._singular = backend.STATUS_REFERENCE_SINGULAR
        self._running = backend.STATUS_RUNNING
        with self.device, cp.cuda.using_allocator(self.pool.malloc), self.stream:
            c, ss, p = self.capacity, self.ss, self.pixels
            self.raw_templates = cp.empty((c, ss, ss), dtype=cp.float32)
            self.templates = cp.empty((c, ss, ss), dtype=cp.float32)
            self.template_norm = cp.empty(c, dtype=cp.float32)
            self.template_sum = cp.empty(c, dtype=cp.float32)
            self.template_inv_norm = cp.empty(c, dtype=cp.float32)
            if self.prepare_icgn:
                self.d_zero_mean = cp.empty((c, p), dtype=cp.float64)
                self.d_gx = cp.empty((c, p), dtype=cp.float64)
                self.d_gy = cp.empty((c, p), dtype=cp.float64)
                self.d_norm = cp.zeros(c, dtype=cp.float64)
                self.d_hinv = cp.zeros((c, self.hinv_width), dtype=cp.float64)
                self.d_status = cp.full(c, self._singular, dtype=cp.uint8)
                if shape == "quadratic":
                    self.reference_kernel = cp.RawKernel(backend._reference_kernel_source_quadratic(),
                                                          "icgn_prepare_reference_quadratic",
                                                          options=("--std=c++14",))
                else:
                    self.reference_kernel = cp.RawKernel(backend._reference_kernel_source(),
                                                          "icgn_prepare_reference", options=("--std=c++14",))
                self.reference_kernel.compile()

    def _open(self) -> None:
        if self._closed:
            raise RuntimeError("slot store is closed")

    def stage(self, rows: np.ndarray, templates: np.ndarray, rings: np.ndarray,
              edges: np.ndarray) -> None:
        """Stage templates with their rings (the pixels just outside each one).

        ``rings`` is float32 ``(m, 4, ss)`` and ``edges`` uint8 ``(m,)``, as
        the stateful protocol's ``template_rings`` and ``template_edges``.
        """
        self._open()
        if self._pending is not None:
            raise RuntimeError("previous stage has not been fenced")
        cp, ss, pixels = self.cp, self.ss, self.pixels
        if rows.dtype != np.int64 or rows.ndim != 1 or len(np.unique(rows)) != len(rows):
            raise ValueError("unique int64 rows required")
        m = len(rows)
        if not m or np.any(rows < 0) or np.any(rows >= self.capacity):
            raise ValueError("invalid stage rows")
        if templates.dtype != np.float32 or templates.shape != (m, ss, ss):
            raise ValueError("invalid stage templates")
        if rings.dtype != np.float32 or rings.shape != (m, 4, ss):
            raise ValueError("invalid stage template rings")
        if edges.dtype != np.uint8 or edges.shape != (m,) or np.any(edges > 15):
            raise ValueError("invalid stage template edges")
        if m * (ss + 2) > np.iinfo(np.int32).max:
            raise ValueError("tiled reference exceeds existing kernel dimensions")
        # The exact-constant shortcut is valid only when OpenCV also takes its
        # constant-template branch. Reject its rare nonzero roundoff variance
        # before uploading or writing any physical generation.
        from .fused_backend import validate_constant_template_statistics
        validate_constant_template_statistics(templates)
        with self.device, cp.cuda.using_allocator(self.pool.malloc), self.stream:
            raw = cp.asarray(templates)
            # Same float32 operations and order as the template setup in CupyFusedZNCCMatcher.__init__.
            zm = raw - raw.mean(axis=(1, 2), keepdims=True)
            norm = cp.sqrt((zm * zm).sum(axis=(1, 2)))
            tsum = zm.sum(axis=(1, 2))
            # Float32 reduction may round the mean of a constant image away
            # from its exact pixel value. OpenCV still treats that finite raw
            # template as constant and returns the all-one response.
            raw_min, raw_max = raw.min(axis=(1, 2)), raw.max(axis=(1, 2))
            constant = cp.isfinite(raw_min) & (raw_min == raw_max)
            norm[constant] = cp.float32(0)
            tsum[constant] = cp.float32(0)
            # Nonfinite references yield an all-zero OpenCV response; only a
            # finite flat reference has the all-one special case.
            inv_norm = cp.where(cp.isfinite(norm), cp.float32(0), cp.float32(np.nan))
            positive = cp.isfinite(norm) & (norm > 0)
            inv_norm[positive] = cp.float32(1.0) / norm[positive]
            # Each IC-GN tile holds a template and its ring, so the central
            # differences at the template edge read only that tile.
            values = dict(raw_templates=raw, templates=zm, template_norm=norm,
                          template_sum=tsum, template_inv_norm=inv_norm)
            keepalive = []
            host_norm = np.zeros(m, dtype=np.float64)
            host_status = np.full(m, self._singular, dtype=np.uint8)
            if self.prepare_icgn:
                side = ss + 2
                tiles = cp.zeros((m, side, side), dtype=cp.float64)
                tiles[:, 1:-1, 1:-1] = raw.astype(cp.float64)
                ring = cp.asarray(rings).astype(cp.float64)
                tiles[:, 1:-1, 0] = ring[:, 0]
                tiles[:, 1:-1, -1] = ring[:, 1]
                tiles[:, 0, 1:-1] = ring[:, 2]
                tiles[:, -1, 1:-1] = ring[:, 3]
                reference = tiles.reshape(m * side, side)
                cx = cp.full(m, ss // 2 + 1, dtype=cp.int32)
                cy = cp.arange(m, dtype=cp.int32) * side + ss // 2 + 1
                d_edges = cp.asarray(edges)
                zero = cp.empty((m, pixels), dtype=cp.float64)
                gx, gy = cp.empty_like(zero), cp.empty_like(zero)
                fnorm = cp.zeros(m, dtype=cp.float64)
                hinv = cp.zeros((m, self.hinv_width), dtype=cp.float64)
                status = cp.full(m, self._singular, dtype=cp.uint8)
                self.reference_kernel(((m + 127) // 128,), (128,),
                                  (reference, np.int32(m * side), np.int32(side), np.int32(m),
                                   cx, cy, d_edges, np.int32(ss // 2), np.int32(pixels),
                                   zero, gx, gy, fnorm, hinv, status))
            # Host mirrors are part of this same physical generation. Singular is a
            # point result, not a session error. They are published only by fence().
                host_norm, host_status = cp.asnumpy(fnorm), cp.asnumpy(status)
                values.update(d_zero_mean=zero, d_gx=gx, d_gy=gy, d_norm=fnorm,
                              d_hinv=hinv, d_status=status)
                keepalive = [tiles, reference, ring, cx, cy, d_edges]
            drows = cp.asarray(rows)
            for name, data in values.items():
                getattr(self, name)[drows] = data
            # Retain staging allocations until all scatter operations complete.
            self._pending = (rows.copy(), host_norm, host_status, values, keepalive, drows)

    def fence(self) -> None:
        self._open()
        # Initial integration uses a device-wide fence so external matcher streams
        # cannot still read a physical row when a later frame reuses its other slot.
        with self.device:
            self.cp.cuda.runtime.deviceSynchronize()
        if self._pending is not None:
            rows, norms, statuses = self._pending[:3]
            self.host_norm[rows] = norms
            self.host_status[rows] = statuses
            self._pending = None

    def zncc_rows(self, rows: np.ndarray) -> dict[str, Any]:
        self._open()
        with self.device, self.cp.cuda.using_allocator(self.pool.malloc), self.stream:
            drows = self.cp.asarray(rows)
            values = {name: getattr(self, name)[drows] for name in
                      ("templates", "template_norm", "template_sum", "template_inv_norm", "raw_templates")}
        self.stream.synchronize()
        return values

    def icgn_fields(self) -> dict[str, Any]:
        self._open()
        if not self.prepare_icgn:
            raise RuntimeError("this reference store has no IC-GN fields")
        result = {name: getattr(self, name) for name in
                  ("d_zero_mean", "d_gx", "d_gy", "d_norm", "d_hinv", "d_status")}
        # Adapter must index these mirrors by the same physical rows as the kernel;
        # never reuse FixedReferenceICGNSession.precomp from an older reference.
        result.update(host_norm=np.frombuffer(self.host_norm.tobytes(), dtype=np.float64),
                      host_status=np.frombuffer(self.host_status.tobytes(), dtype=np.uint8),
                      host_usable=self.host_status == self._running)
        return result

    def close(self) -> None:
        if self._closed:
            return
        self.fence()
        self._closed = True
        self._pending = None
        for name in ("raw_templates", "templates", "template_norm", "template_sum", "template_inv_norm",
                     "d_zero_mean", "d_gx", "d_gy", "d_norm", "d_hinv", "d_status", "reference_kernel"):
            setattr(self, name, None)
        with self.device:
            self.pool.free_all_blocks()
