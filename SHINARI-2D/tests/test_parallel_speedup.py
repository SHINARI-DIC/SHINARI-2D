"""Compare selected TplMatch outputs for serial and configured worker counts.
Fixed-seed translated images support equality and mean-displacement checks.
Timing is informational: speedup and actual worker utilization are not asserted.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters

pytestmark = pytest.mark.slow


@pytest.fixture
def synthetic_pair():
    """Generate an image pair with random texture and a known translation."""
    rng = np.random.default_rng(42)
    # Use an 800-by-600 image and an 8 px grid step for the comparison.
    H, W = 600, 800
    ref = rng.integers(0, 256, size=(H, W), dtype=np.uint8)
    # +3 px X, +2 px Y shift
    cur = np.roll(np.roll(ref, 3, axis=1), 2, axis=0)
    roi = (50, 50, W - 100, H - 100)
    return ref, cur, roi


def _run_once(ref, cur, roi, n_workers: int):
    params = DICParameters(
        method="TplMatch",
        subset_size=21,
        step_size=8,
        search_range=10,
        update_reference=False,
        n_workers=n_workers,
    )
    engine = DICEngine(params)
    engine.set_reference_image(ref, roi=roi)
    t0 = time.perf_counter()
    result = engine.process_frame(cur)
    elapsed = time.perf_counter() - t0
    engine.close()
    return result, elapsed


def test_parallel_matches_serial(synthetic_pair):
    """Check displacement, correlation, and exx equality for serial and automatic workers."""
    ref, cur, roi = synthetic_pair

    res_serial, t_serial = _run_once(ref, cur, roi, n_workers=1)
    res_parallel, t_parallel = _run_once(ref, cur, roi, n_workers=0)  # auto

    # Compare the selected output arrays for the same input.
    np.testing.assert_array_equal(res_serial.displacements, res_parallel.displacements)
    np.testing.assert_array_equal(res_serial.correlation, res_parallel.correlation)
    np.testing.assert_array_equal(res_serial.exx, res_parallel.exx)

    # mean displacement should be close to ~(3, 2) px (shift consistency check)
    u_mean = float(np.mean(res_serial.displacements[..., 0]))
    v_mean = float(np.mean(res_serial.displacements[..., 1]))
    assert 2.8 < u_mean < 3.2, f"u_mean={u_mean}"
    assert 1.8 < v_mean < 2.2, f"v_mean={v_mean}"

    print(f"\n[bench] serial={t_serial*1000:.1f} ms  parallel={t_parallel*1000:.1f} ms  "
          f"speedup={t_serial/max(t_parallel,1e-6):.2f}x  "
          f"(cpus={os.cpu_count()})")


def test_requested_worker_counts_two_and_four_match_displacements(synthetic_pair):
    """Check displacement equality for requested worker counts of 2 and 4."""
    ref, cur, roi = synthetic_pair
    res2, _ = _run_once(ref, cur, roi, n_workers=2)
    res4, _ = _run_once(ref, cur, roi, n_workers=4)
    np.testing.assert_array_equal(res2.displacements, res4.displacements)


def test_small_roi_has_finite_displacements_with_automatic_workers(synthetic_pair):
    """Check that the supplied small-ROI result contains a finite displacement value."""
    ref, cur, _ = synthetic_pair
    # Use a 60-by-60 px ROI with a 15 px subset and 10 px grid step.
    tiny_roi = (300, 300, 60, 60)
    params = DICParameters(
        method="TplMatch",
        subset_size=15,
        step_size=10,
        search_range=8,
        update_reference=False,
        n_workers=0,
    )
    engine = DICEngine(params)
    engine.set_reference_image(ref, roi=tiny_roi)
    result = engine.process_frame(cur)
    engine.close()
    # actually contains valid values (not all NaN)
    assert np.isfinite(result.displacements).any()


def test_close_idempotent():
    """Check that closing a newly constructed engine twice raises no exception."""
    engine = DICEngine(DICParameters(method="TplMatch"))
    engine.close()
    engine.close()  # no exception on the second call
