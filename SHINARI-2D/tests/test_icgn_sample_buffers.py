"""Check IC-GN sample-buffer lifetimes without duplicating solver accuracy tests."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock, local

import cv2
import numpy as np
import pytest
from scipy import ndimage

from src.core.dic_engine import OpenCVBackend


def _prepared(interp="bspline5"):
    rng = np.random.default_rng(53)
    reference = cv2.GaussianBlur(
        rng.normal(120., 30., (96, 96)).astype(np.float32), (0, 0), 1.1
    )
    current = cv2.warpAffine(
        reference, np.float64([[1., 0., .25], [0., 1., -.125]]), (96, 96),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101,
    )
    precomp = OpenCVBackend._icgn_precompute_at(reference, 48, 48, 21)
    prepared = OpenCVBackend._icgn_prepare_frame(current, interp)
    # Both are inputs, including when a shared reference serves two workers.
    for array in (*precomp[:5], prepared):
        array.setflags(write=False)
    return precomp, prepared


def _input_state(precomp, prepared):
    return tuple((array.dtype.str, array.shape, array.strides,
                  array.flags.writeable, array.tobytes())
                 for array in (*precomp[:5], prepared))


def _result_state(result):
    return np.asarray(result[:-1], dtype=np.float64).tobytes(), bool(result[-1])


@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
def test_each_sample_preserves_coordinates_values_and_reuses_buffers(monkeypatch, interp):
    precomp, prepared = _prepared(interp)
    before = _input_state(precomp, prepared)
    xi, eta = precomp[:2]
    x0, y0 = 48.215255765059304, 47.87654321
    initial = (-.2181503196640512, .0625, -.03125, -.234567891, .015625, -.0625)
    # This input distinguishes the original association in actual float64 bits.
    assert np.any((x0 + xi + initial[0]) != (x0 + (xi + initial[0])))
    # Two exact binary-rational inverse increments give three known warps.
    # This exercises changing coordinates and the final sample without copying
    # the production iteration or depending on image-driven convergence.
    u, ux, uy, v, vx, vy = initial
    first = (u, (1. + ux) * 1.125 - 1., uy * .875,
             v, vx * 1.125, (1. + vy) * .875 - 1.)
    u, ux, uy, v, vx, vy = first
    second = (u, (1. + ux) * .9375 - 1., uy * 1.0625,
              v, vx * .9375, (1. + vy) * 1.0625 - 1.)
    expected_warps = (initial, first, second)
    increments = iter((
        np.diag(np.float64([1.125, .875, 1.])),
        np.diag(np.float64([.9375, 1.0625, 1.])),
    ))
    monkeypatch.setattr(np.linalg, "inv", lambda _matrix: next(increments))
    real_map = ndimage.map_coordinates
    held = []

    def checked(image, coordinates, output=None, **kwargs):
        assert isinstance(coordinates, np.ndarray)
        assert isinstance(output, np.ndarray)
        p0, p1, p2, p3, p4, p5 = expected_warps[len(held)]
        # Retain the pre-optimization expressions as the rounding-order oracle.
        wx = x0 + xi + p0 + p1 * xi + p2 * eta
        wy = y0 + eta + p3 + p4 * xi + p5 * eta
        expected_coordinates = np.asarray((wy, wx))
        assert coordinates.dtype == expected_coordinates.dtype
        assert coordinates.shape == expected_coordinates.shape
        assert coordinates.tobytes() == expected_coordinates.tobytes()
        expected = real_map(image, (wy, wx), **kwargs)
        actual = real_map(image, coordinates, output=output, **kwargs)
        assert actual is output
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
        assert coordinates.tobytes() == expected_coordinates.tobytes()
        held.append((coordinates, output))
        return actual

    monkeypatch.setattr(ndimage, "map_coordinates", checked)
    result = OpenCVBackend._icgn_refine(
        precomp, prepared, x0, y0, initial, max_iter=2, conv_tol=0., interp=interp,
    )
    assert result[-1]
    assert len(held) == 3  # two iterations plus the exact final warp
    assert all(coords is held[0][0] and output is held[0][1] for coords, output in held)
    assert _input_state(precomp, prepared) == before


def test_sample_buffers_are_private_across_parallel_and_repeated_calls(monkeypatch):
    precomp, prepared = _prepared()
    before = _input_state(precomp, prepared)
    real_map = ndimage.map_coordinates
    thread_state, lock, rendezvous = local(), Lock(), Barrier(2)
    held = {}

    def checked(image, coordinates, output=None, **kwargs):
        assert isinstance(coordinates, np.ndarray)
        assert isinstance(output, np.ndarray)
        assert not np.shares_memory(coordinates, output)
        for source in (*precomp[:5], prepared):
            assert not np.shares_memory(coordinates, source)
            assert not np.shares_memory(output, source)
        with lock:
            rows = held.setdefault(thread_state.label, [])
            first = not rows
            rows.append((coordinates, output))
        if first and thread_state.label[1] == 0:
            snapshot = coordinates.tobytes()
            rendezvous.wait(timeout=5.)
            assert coordinates.tobytes() == snapshot
        return real_map(image, coordinates, output=output, **kwargs)

    monkeypatch.setattr(ndimage, "map_coordinates", checked)

    def solve(worker):
        for invocation in range(2):
            thread_state.label = (worker, invocation)
            seed = (.125 * (worker + invocation + 1), 0., 0., -.125, 0., 0.)
            result = OpenCVBackend._icgn_refine(
                precomp, prepared, 48., 48., seed, max_iter=2, conv_tol=0.,
            )
            assert result[-1]

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(solve, worker) for worker in range(2)]
        for future in futures:
            future.result(timeout=10.)
    assert len(held) == 4
    calls = list(held.values())
    for index, rows in enumerate(calls):
        assert len(rows) == 3
        assert all(coords is rows[0][0] and output is rows[0][1] for coords, output in rows)
        for other in calls[:index]:
            for array in rows[0]:
                for other_array in other[0]:
                    assert not np.shares_memory(array, other_array)
    assert _input_state(precomp, prepared) == before


def test_partial_sample_failure_preserves_inputs_and_next_refinement(monkeypatch):
    precomp, prepared = _prepared()
    before = _input_state(precomp, prepared)
    args = (precomp, prepared, 48.25, 47.875, (.125, 0., 0., -.125, 0., 0.))
    expected = OpenCVBackend._icgn_refine(*args, max_iter=2, conv_tol=0.)
    assert expected[-1]

    class PartialSampleError(RuntimeError):
        pass

    def fail_after_write(image, coordinates, output=None, **kwargs):
        assert isinstance(output, np.ndarray)
        output[:output.size // 2] = np.nan
        raise PartialSampleError("controlled partial interpolation")

    with monkeypatch.context() as local_patch:
        local_patch.setattr(ndimage, "map_coordinates", fail_after_write)
        with pytest.raises(PartialSampleError, match="controlled partial interpolation"):
            OpenCVBackend._icgn_refine(*args, max_iter=2, conv_tol=0.)
    assert _input_state(precomp, prepared) == before
    actual = OpenCVBackend._icgn_refine(*args, max_iter=2, conv_tol=0.)
    assert _result_state(actual) == _result_state(expected)
    assert _input_state(precomp, prepared) == before
