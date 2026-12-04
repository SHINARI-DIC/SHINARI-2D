"""Check current GPU-worker CPU data contracts and OS lease ownership.

These tests execute the bundled OpenCV matcher and the real operating-system
file lock. They do not import retired Torch code or qualify CUDA execution.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.gpu.device_lock import GPUDeviceBusyError, GPUDeviceLease
from src.gpu_worker.shinari_gpu_zncc.adapter import (
    ShinariZNCCAdapter,
    ZNCCIntegrationMode,
)


@pytest.fixture
def cpu_adapter_inputs():
    # Include centers whose search areas meet image edges. The reference pair
    # is held constant to test copying, not subpixel measurement accuracy.
    reference = np.random.default_rng(17).integers(
        0, 256, size=(96, 112), dtype=np.uint8
    )
    centers = np.asarray([[10.0, 10.0], [101.0, 85.0], [56.0, 48.0]])
    return reference, centers


def _cpu_adapter(reference, centers):
    return ShinariZNCCAdapter(
        reference,
        centers,
        subset_size=21,
        search_range=12,
        mode=ZNCCIntegrationMode(),
        backend="cpu",
        cpu_workers=1,
    )


def test_current_cpu_adapter_keeps_copied_inputs_and_edge_rows(cpu_adapter_inputs):
    reference, centers = cpu_adapter_inputs
    current = reference.copy()
    expected_centers = centers.copy()
    # Capture the unchanged-input control first. Parabolic refinement can
    # produce a nonzero offset even for identical images when neighboring
    # correlation scores are asymmetric; this test makes no zero-error claim.
    with _cpu_adapter(current.copy(), expected_centers.copy()) as control:
        expected = control.process_frame(current)
    with _cpu_adapter(reference, centers) as adapter:
        reference[:] = 0
        centers[:] = -1000
        assert not np.shares_memory(adapter.matcher.reference, reference)
        assert not np.shares_memory(adapter.centers, centers)
        np.testing.assert_array_equal(adapter.matcher.reference, current)
        np.testing.assert_array_equal(adapter.centers, expected_centers)
        frame = adapter.process_frame(current)
        assert expected.valid.tolist() == [True, True, True]
        assert frame.valid.tolist() == [True, True, True]
        assert [row[0] for row in frame.as_tuples()] == [0, 1, 2]
        # Identical immutable inputs, matcher, and method must give identical
        # output despite destructive changes to the constructor's input arrays.
        for name in ("u", "v", "center_x", "center_y", "correlation", "valid"):
            np.testing.assert_array_equal(
                getattr(frame, name), getattr(expected, name), err_msg=name
            )
        for name in ("peak_x", "peak_y", "score", "cross", "valid", "response_bounds"):
            np.testing.assert_array_equal(
                getattr(frame.compact, name), getattr(expected.compact, name),
                err_msg="compact." + name,
            )


def test_current_cpu_adapter_returns_immutable_independent_arrays(cpu_adapter_inputs):
    reference, centers = cpu_adapter_inputs
    with _cpu_adapter(reference, centers) as adapter:
        frame = adapter.process_frame(reference.copy())
        arrays = {
            "u": frame.u,
            "v": frame.v,
            "center_x": frame.center_x,
            "center_y": frame.center_y,
            "correlation": frame.correlation,
            "valid": frame.valid,
            "peak_x": frame.compact.peak_x,
            "peak_y": frame.compact.peak_y,
            "score": frame.compact.score,
            "cross": frame.compact.cross,
            "compact_valid": frame.compact.valid,
            "response_bounds": frame.compact.response_bounds,
        }
        for name, array in arrays.items():
            assert array is not None and array.size > 0, name
            assert not array.flags.writeable, name
            with pytest.raises(ValueError):
                array.flat[0] = array.flat[0]
        assert not np.shares_memory(frame.valid, frame.compact.valid)
        assert not np.shares_memory(frame.correlation, frame.compact.score)
        assert not np.shares_memory(frame.center_x, adapter.centers)
        assert not np.shares_memory(frame.center_y, adapter.centers)
        snapshot = {name: array.copy() for name, array in arrays.items()}
        reference[:] = 0
        centers[:] = -1000
        for name, array in arrays.items():
            np.testing.assert_array_equal(array, snapshot[name], err_msg=name)


def test_current_gpu_device_lease_rejects_owner_then_reacquires_after_release(tmp_path):
    path = tmp_path / "device0.lock"
    first = GPUDeviceLease(path)
    second = GPUDeviceLease(path)
    try:
        assert first.acquire() is first
        assert first.acquire() is first  # Reentry retains the existing ownership.
        with pytest.raises(GPUDeviceBusyError):
            second.acquire()
        first.close()
        assert second.acquire() is second
        # A successful reacquisition must hold the OS lock, not merely return.
        with pytest.raises(GPUDeviceBusyError):
            first.acquire()
        second.close()
        assert first.acquire() is first
        first.close()
        first.close()  # Repeated release is harmless.
        with second:
            with pytest.raises(GPUDeviceBusyError):
                first.acquire()
        assert first.acquire() is first  # Context exit releases ownership too.
    finally:
        second.close()
        first.close()
