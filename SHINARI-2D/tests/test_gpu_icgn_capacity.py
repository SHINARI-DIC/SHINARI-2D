"""Bounded global sample workspace; explicit CUDA checks preserve solver math."""
import os
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from src.gpu_worker.shinari_gpu_zncc import icgn_backend as gpu
from src.gpu_worker.shinari_gpu_zncc import icgn_reference as cpu

GPU = pytest.mark.skipif(os.environ.get("SHINARI_TEST_CUDA") != "1",
                         reason="explicit real CUDA run required")


@pytest.mark.parametrize("interpolation", ["bspline3", "bspline5"])
def test_global_workspace_changes_only_sample_addressing(interpolation):
    a = gpu._refine_kernel_source(128, interpolation)
    b = gpu._refine_kernel_source(128, interpolation, "global")
    assert a.split('extern "C" __global__')[0] == b.split('extern "C" __global__')[0]
    assert a.split("    int* bad =")[1] == b.split("    int* bad =")[1]
    assert "sample_workspace + (size_t)blockIdx.x * pixels" in b
    assert "item_base + (int)blockIdx.x" in b


def pair(size=160):
    import cv2
    ref = cv2.GaussianBlur(np.random.default_rng(7632).normal(0, 64, (size, size)).astype(np.float32), (0, 0), .9)
    cur = cv2.warpAffine(ref, np.float32([[1, 0, .35], [0, 1, -.25]]), (size, size),
                         flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return ref, cur


@GPU
@pytest.mark.parametrize("interpolation", ["bspline3", "bspline5"])
def test_shared_and_global_results_are_all_bytes_equal(interpolation):
    reference, current = pair()
    x = np.array([40, 65, 90, 110], np.int64)
    y = np.array([50, 75, 90, 110], np.int64)
    settings = cpu.ICGNSettings(interpolation=interpolation, max_iter=3, seed_retry=False)
    args = (reference, x, y, 21, settings)
    with gpu.FixedReferenceICGNSession(*args, sample_storage="shared") as a, \
         gpu.FixedReferenceICGNSession(*args, sample_storage="global",
            sample_workspace_bytes=2 * 21 * 21 * 8) as b:
        rows = np.array([3, 0, 3, 1], np.int64)
        ox, oy = x[rows].astype(np.float64), y[rows].astype(np.float64)
        ox[2] += .25
        seed = np.array([True, False, True, True])
        p = np.zeros((4, 6), np.float64)
        ra = a.refine_batch(a.prepare_frame(current), current.shape, settings, a.precomp, rows, ox, oy, p, seed)
        rb = b.refine_batch(b.prepare_frame(current), current.shape, settings, b.precomp, rows, ox, oy, p, seed)
        for name in ("p", "zncc", "iterations", "status", "converged"):
            left, right = getattr(ra, name), getattr(rb, name)
            assert left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes(), name
        assert b._sample_workspace.shape[0] == 2


@GPU
@pytest.mark.parametrize("subset", ["device_boundary", 151])
def test_auto_capacity_path_preserves_existing_cpu_reproduction_gate(subset):
    import cupy as cp
    reference, current = pair(192)
    x = y = np.array([96], np.int64)
    settings = cpu.ICGNSettings(interpolation="bspline5", max_iter=2, seed_retry=False)
    if subset == "device_boundary":
        limit = int(cp.cuda.Device(0).attributes["MaxSharedMemoryPerBlockOptin"])
        below = 5
        fixed_bytes = 128 * 60 + gpu._AFFINE_STATIC_SHARED_BYTES
        while ((below + 2) ** 2 * 8 + fixed_bytes) <= limit:
            below += 2
        # below is the largest odd ss whose ss^2 sample array fits.
        assert below ** 2 * 8 + fixed_bytes <= limit
        with gpu.FixedReferenceICGNSession(reference, x, y, below, settings) as inside:
            assert inside.sample_storage == "shared"
        subset = below + 2
        assert subset ** 2 * 8 + fixed_bytes > limit
        print(f"ICGN-CAPACITY shared_limit={limit} below={below} above={subset}", flush=True)
    pre = cpu.prepare_reference(reference, x, y, subset)
    prepared = cpu.prepare_current(current, "bspline5", backend="emulation")
    rows = np.array([0], np.int64)
    ox, oy, initial, valid = x.astype(np.float64), y.astype(np.float64), np.zeros((1, 6)), np.ones(1, bool)
    expected = cpu.refine_batch(prepared, current.shape, settings, pre, rows, ox, oy, initial, valid,
                                backend="emulation")
    with gpu.FixedReferenceICGNSession(reference, x, y, subset, settings) as session:
        assert session.sample_storage == "global"
        actual = session.refine_batch(session.prepare_frame(current), current.shape, settings,
                                     session.precomp, rows, ox, oy, initial, valid)
    np.testing.assert_array_equal(actual.status, expected.status)
    np.testing.assert_array_equal(actual.iterations, expected.iterations)
    np.testing.assert_array_equal(actual.converged, expected.converged)
    assert cpu.accepted_mask(expected.status).all()
    # Same CUDA-vs-emulation gate as test_gpu_icgn_cuda: stored translations
    # exact float32 bits; score and four affine gradients within 1e-12.
    np.testing.assert_array_equal(actual.p[:, [0, 3]].astype(np.float32).view(np.uint32),
                                  expected.p[:, [0, 3]].astype(np.float32).view(np.uint32))
    np.testing.assert_allclose(actual.p[:, [1, 2, 4, 5]], expected.p[:, [1, 2, 4, 5]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual.zncc, expected.zncc, rtol=0, atol=1e-12)


# ------------------------------------------------------------ quadratic shape
# Dynamic shared bytes of icgn_refine_quadratic per 128 threads: twelve b sums
# per thread, the flags, and the 256 bytes kept for its static shared memory.
QUADRATIC_FIXED_BYTES = 12 * 128 * 8 + 128 * 4 + gpu._QUADRATIC_STATIC_SHARED_BYTES


@pytest.mark.parametrize("interpolation", ["bspline3", "bspline5"])
def test_quadratic_global_workspace_changes_only_sample_addressing(interpolation):
    a = gpu._refine_kernel_source_quadratic(128, interpolation)
    b = gpu._refine_kernel_source_quadratic(128, interpolation, "global")
    assert a.split('extern "C" __global__')[0] == b.split('extern "C" __global__')[0]
    assert a.split("    int* bad =")[1] == b.split("    int* bad =")[1]
    assert "sample_workspace + (size_t)blockIdx.x * pixels" in b
    assert "item_base + (int)blockIdx.x" in b


def _quadratic_start(rows):
    start = np.zeros((len(rows), 12), np.float64)
    start[:, [1, 2, 4, 5]] = (2e-3, -1e-3, 1.5e-3, -2e-3)
    start[:, 6:12] = (3e-4, -2e-4, 1e-4, -1e-4, 2e-4, -3e-4)
    return start


@GPU
@pytest.mark.parametrize("interpolation", ["bspline3", "bspline5"])
def test_quadratic_shared_and_global_results_are_all_bytes_equal(interpolation):
    reference, current = pair()
    x = np.array([40, 65, 90, 110], np.int64)
    y = np.array([50, 75, 90, 110], np.int64)
    settings = cpu.ICGNSettings(interpolation=interpolation, max_iter=3, seed_retry=False,
                                shape="quadratic")
    args = (reference, x, y, 21, settings)
    with gpu.FixedReferenceICGNSession(*args, sample_storage="shared") as a, \
         gpu.FixedReferenceICGNSession(*args, sample_storage="global",
            sample_workspace_bytes=2 * 21 * 21 * 8) as b:
        assert a.algorithm == b.algorithm == gpu.FixedReferenceICGNSession.quadratic_algorithm
        rows = np.array([3, 0, 3, 1], np.int64)
        ox, oy = x[rows].astype(np.float64), y[rows].astype(np.float64)
        ox[2] += .25
        seed = np.array([True, False, True, True])
        p = _quadratic_start(rows)
        ra = a.refine_batch(a.prepare_frame(current), current.shape, settings, a.precomp, rows, ox, oy, p, seed)
        rb = b.refine_batch(b.prepare_frame(current), current.shape, settings, b.precomp, rows, ox, oy, p, seed)
        for name in ("p", "zncc", "iterations", "status", "converged"):
            left, right = getattr(ra, name), getattr(rb, name)
            assert left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes(), name
        assert ra.p.shape == (4, 12)
        assert b._sample_workspace.shape[0] == 2


@GPU
@pytest.mark.parametrize("subset", ["device_boundary", 151])
def test_quadratic_auto_capacity_path_reproduces_the_reference(subset):
    import cupy as cp
    reference, current = pair(192)
    x = y = np.array([96], np.int64)
    settings = cpu.ICGNSettings(interpolation="bspline5", max_iter=2, seed_retry=False,
                                shape="quadratic")
    if subset == "device_boundary":
        limit = int(cp.cuda.Device(0).attributes["MaxSharedMemoryPerBlockOptin"])
        below = 5
        while ((below + 2) ** 2 * 8 + QUADRATIC_FIXED_BYTES) <= limit:
            below += 2
        assert below ** 2 * 8 + QUADRATIC_FIXED_BYTES <= limit
        with gpu.FixedReferenceICGNSession(reference, x, y, below, settings) as inside:
            assert inside.sample_storage == "shared"
        subset = below + 2
        assert subset ** 2 * 8 + QUADRATIC_FIXED_BYTES > limit
        print(f"ICGN-QUADRATIC-CAPACITY shared_limit={limit} below={below} above={subset}", flush=True)
    pre = cpu.prepare_reference(reference, x, y, subset, shape="quadratic")
    prepared = cpu.prepare_current(current, "bspline5", backend="emulation")
    rows = np.array([0], np.int64)
    ox, oy, valid = x.astype(np.float64), y.astype(np.float64), np.ones(1, bool)
    initial = _quadratic_start(rows)
    expected = cpu.refine_batch(prepared, current.shape, settings, pre, rows, ox, oy, initial, valid,
                                backend="emulation")
    with gpu.FixedReferenceICGNSession(reference, x, y, subset, settings) as session:
        assert session.sample_storage == "global"
        actual = session.refine_batch(session.prepare_frame(current), current.shape, settings,
                                     session.precomp, rows, ox, oy, initial, valid)
    np.testing.assert_array_equal(actual.status, expected.status)
    np.testing.assert_array_equal(actual.iterations, expected.iterations)
    np.testing.assert_array_equal(actual.converged, expected.converged)
    assert cpu.accepted_mask(expected.status).all()
    # The CUDA-vs-reference gate of test_gpu_icgn_cuda: float32 translations
    # bit-identical, gradients and ZNCC within 1e-12, second derivatives within
    # 1e-12 / h (h = subset half width).
    np.testing.assert_array_equal(actual.p[:, [0, 3]].astype(np.float32).view(np.uint32),
                                  expected.p[:, [0, 3]].astype(np.float32).view(np.uint32))
    np.testing.assert_allclose(actual.p[:, [1, 2, 4, 5]], expected.p[:, [1, 2, 4, 5]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual.p[:, 6:12], expected.p[:, 6:12], rtol=0, atol=1e-12 / (subset // 2))
    np.testing.assert_allclose(actual.zncc, expected.zncc, rtol=0, atol=1e-12)


# ------------------------------------------- the shared kernel's shared memory
# The refine kernel's source does not depend on the subset size, so CuPy gives
# every session of one process with the same shape function, interpolation,
# thread count and sample storage the same compiled CUDA function, and with it
# one dynamic shared-memory limit. Up to 1.24.0 a session set that limit only
# when it was made: a session made later for a smaller subset lowered it below
# a larger session's need, and that larger session's next launch failed with
# CUDA_ERROR_INVALID_VALUE (progressive analysis makes one session per size).


@pytest.fixture
def shared_function_cupy(monkeypatch):
    """A CuPy stand-in whose kernels of equal source and name share one limit."""
    limits, launches = {}, []

    class Kernel:
        def __init__(self, source, name, **_options):
            self.function = (source, name)

        def compile(self):
            pass

        @property
        def max_dynamic_shared_size_bytes(self):
            return limits.get(self.function, 48 * 1024)

        @max_dynamic_shared_size_bytes.setter
        def max_dynamic_shared_size_bytes(self, value):
            limits[self.function] = int(value)

        def __call__(self, grid, block, arguments, shared_mem=0):
            limit = limits.get(self.function, 48 * 1024)
            if shared_mem > limit:  # as cuLaunchKernel refuses it
                raise RuntimeError("CUDA_ERROR_INVALID_VALUE: invalid argument")
            launches.append((self.function, int(shared_mem), limit))

    class Device:
        attributes = {"MaxSharedMemoryPerBlockOptin": 101376}  # RTX 4080 SUPER

        def __init__(self, *_args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

    class Pool:
        def malloc(self, *_args):
            pass

        def free_all_blocks(self):
            pass

    class Event:
        def record(self):
            pass

        def synchronize(self):
            pass

    fake = SimpleNamespace(
        asarray=np.asarray, asnumpy=np.asarray, empty=np.empty, zeros=np.zeros, full=np.full,
        float32=np.float32, float64=np.float64, uint8=np.uint8, int32=np.int32,
        RawKernel=Kernel, cuda=SimpleNamespace(
            Device=Device, MemoryPool=Pool, Event=Event,
            using_allocator=lambda *_args: nullcontext(), get_elapsed_time=lambda *_args: 0.0,
            get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None)),
    )
    monkeypatch.setattr(gpu, "_require_cupy", lambda: fake)
    return limits, launches


def _refine_every_point(session, settings):
    rows = np.arange(session.n, dtype=np.int64)
    origin_x = session.precomp.center_x.astype(np.float64)
    origin_y = session.precomp.center_y.astype(np.float64)
    return session.refine_batch(None, session.image_shape, settings, session.precomp, rows,
                                origin_x, origin_y, np.zeros((session.n, session.width)),
                                np.ones(session.n, dtype=bool))


def test_affine_static_storage_counts_towards_the_64_kib_limit(shared_function_cupy, monkeypatch):
    device = gpu._require_cupy().cuda.Device
    monkeypatch.setitem(device.attributes, "MaxSharedMemoryPerBlockOptin", 65536)
    reference = np.zeros((120, 120), np.float32)
    center = np.array([60], np.int64)
    for subset, expected in ((83, "shared"), (85, "global")):
        with gpu.FixedReferenceICGNSession(reference, center, center, subset, cpu.ICGNSettings()) as session:
            assert session.sample_storage == expected


@pytest.mark.parametrize("shape", ["affine", "quadratic"])
@pytest.mark.parametrize("storage", ["shared", "global"])
def test_each_launch_sets_its_session_shared_memory_limit(shared_function_cupy, shape, storage):
    limits, launches = shared_function_cupy
    reference = np.zeros((96, 96), np.float32)
    x, y = np.array([30, 48, 66], np.int64), np.array([48, 48, 48], np.int64)
    settings = cpu.ICGNSettings(interpolation="bspline5", seed_retry=False, shape=shape)
    # Two rows per global launch at subset 33, so that path launches twice.
    options = {"sample_storage": storage, "sample_workspace_bytes": 2 * 33 * 33 * 8}
    large = gpu.FixedReferenceICGNSession(reference, x, y, 33, settings, **options)
    small = gpu.FixedReferenceICGNSession(reference, x, y, 21, settings, **options)
    try:
        function = large.refine_kernel.function
        assert small.refine_kernel.function == function
        if storage == "shared":
            # Made last, the smaller session left its own, smaller limit.
            assert limits[function] == small.shared_bytes < large.shared_bytes
        else:
            # Global samples need the same bytes at every size; let another
            # session of this function have lowered the limit.
            assert small.shared_bytes == large.shared_bytes
            limits[function] = small.shared_bytes // 2
        for session in (large, small, large):
            launches.clear()
            _refine_every_point(session, settings)
            refine = [launch for launch in launches if launch[0] == function]
            assert len(refine) == (2 if storage == "global" and session is large else 1)
            assert all(requested == limit == session.shared_bytes
                       for _used, requested, limit in refine)
            # A quadratic session then runs its fold test once (worker 0.14.5),
            # without dynamic shared memory.
            fold = [launch for launch in launches if launch[0] != function]
            assert len(fold) == (1 if shape == "quadratic" else 0)
            assert all(used[1] == "icgn_min_jacobian_quadratic" and requested == 0
                       for used, requested, _limit in fold)
    finally:
        small.close()
        large.close()


@GPU
@pytest.mark.parametrize("shape", ["affine", "quadratic"])
def test_larger_session_still_launches_after_a_smaller_one_is_made(shape):
    reference, current = pair(200)
    x = np.array([70, 100, 130], np.int64)
    y = np.array([100, 100, 100], np.int64)
    settings = cpu.ICGNSettings(interpolation="bspline5", shape=shape)
    rows = np.arange(3, dtype=np.int64)
    origin_x, origin_y = x.astype(np.float64), y.astype(np.float64)
    start = np.zeros((3, 12 if shape == "quadratic" else 6), np.float64)
    seeds = np.ones(3, bool)

    def refine(session):
        return session.refine_batch(session.prepare_frame(current), current.shape, settings,
                                    session.precomp, rows, origin_x, origin_y, start, seeds)

    with gpu.FixedReferenceICGNSession(reference, x, y, 33, settings) as large:
        alone = refine(large)
        with gpu.FixedReferenceICGNSession(reference, x, y, 21, settings) as small:
            with large.device:
                # One driver function (CuPy wraps it in a new object per kernel).
                assert small.refine_kernel.kernel.ptr == large.refine_kernel.kernel.ptr
                assert int(large.refine_kernel.max_dynamic_shared_size_bytes) == small.shared_bytes
            assert small.shared_bytes < large.shared_bytes
            after = refine(large)
            refine(small)
            again = refine(large)
    assert cpu.accepted_mask(alone.status).any()
    for result in (after, again):
        for name in ("p", "zncc", "iterations", "status", "converged"):
            left, right = getattr(result, name), getattr(alone, name)
            assert left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes(), name
