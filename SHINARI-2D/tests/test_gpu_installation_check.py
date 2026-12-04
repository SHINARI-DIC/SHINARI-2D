"""Exercise the setup fixture and its handoff to the real GPU record writer."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.gpu_qualification import check_installation as check
from scripts.verify_runtime import gpu_installation_images
from src.core.gpu_execution import (
    GPU_INSTALLATION_CHECK,
    get_mode,
    gpu_capability_key,
    gpu_installation_frame_failures,
)

CHECK = GPU_INSTALLATION_CHECK
GRID = (19, 19)


def _frame_result(true_u, true_v, seed):
    noise = np.random.default_rng(seed).normal(0.0, 0.004, (2, *GRID))
    return SimpleNamespace(u=true_u + noise[0], v=true_v + noise[1])


@pytest.fixture
def frames(monkeypatch):
    results = [_frame_result(u, v, index) for index, (u, v) in enumerate(CHECK.shifts_px)]
    meta = {
        "planned_backend": "gpu", "actual_backend": "gpu", "gpu_attempted": True,
        "completed": True, "cpu_fallback": False, "capability_key": "carryover:icgn:bspline5",
        "provider_record": {
            "last_actual_device": "cuda:0", "selected_backend": "cuda-fused",
            "image_edge_policy": "one_sided", "fused_qualified": True,
            "last_algorithm": "cupy-fused-shared", "last_cpu_verified_subsets": 0,
            "last_subpixel_method": "icgn",
            "icgn": {"interpolation": "bspline5", "shape": "affine", "actual_device": "cuda:0"},
            "stateful": {"mode": "carryover", "frame_index": 2, "state_epoch": 2},
            "carryover": {"frames": 2, "points": 2 * CHECK.points},
        },
    }
    calls = []

    def execute(params, reference, roi, get_frames, count):
        targets = list(get_frames())
        calls.append((params, reference, roi, targets, count))
        return SimpleNamespace(results=results, execution_meta=meta)

    monkeypatch.setattr(check, "execute_frame_sequence", execute)
    return results, meta, calls


def test_check_runs_the_default_carryover_route_on_three_float32_images(frames):
    _, _, calls = frames
    check.measure_installation()
    (params, reference, roi, targets, count), = calls
    assert get_mode(params) == "required"
    assert params.method == "TplMatch" and params.extra["intensity_mode"] == "native"
    assert (params.subset_size, params.step_size, params.search_range) == (9, 10, 45)
    assert params.fixed_reference_carryover and not params.update_reference
    assert not params.adaptive_reference and not params.global_motion_comp
    assert params.subpixel_method == "icgn" and params.icgn_interp == "bspline5"
    assert params.icgn_shape == "affine" and params.icgn_fallback == "nan"
    assert gpu_capability_key(params) == CHECK.capability_key == "carryover:icgn:bspline5"
    assert count == len(targets) == 2 and roi == CHECK.roi
    assert reference.dtype == np.float32 and reference.shape == (256, 256)
    assert all(target.dtype == np.float32 and target.shape == (256, 256) for target in targets)


def test_each_frame_reports_valid_points_medians_and_error_percentiles(frames):
    results, _, _ = frames
    results[0].v[0, 0] = np.nan
    results[1].u[3, 4] = np.nan
    evidence = check.measure_installation()
    assert (evidence["fixture"], evidence["frames"], evidence["points"]) == (CHECK.fixture, 2, 361)
    assert evidence["capability_key"] == "carryover:icgn:bspline5"
    assert evidence["stateful_mode"] == "carryover"
    assert evidence["actual_device"] == evidence["icgn_device"] == "cuda:0"
    for frame, result, (true_u, true_v) in zip(evidence["frame_results"], results, CHECK.shifts_px):
        valid = np.isfinite(result.u) & np.isfinite(result.v)
        error = np.hypot(result.u[valid] - true_u, result.v[valid] - true_v)
        assert (frame["true_u_px"], frame["true_v_px"]) == (true_u, true_v)
        assert frame["valid_points"] == 360
        assert frame["median_u_px"] == pytest.approx(np.median(result.u[valid]))
        assert frame["median_v_px"] == pytest.approx(np.median(result.v[valid]))
        assert frame["p95_error_px"] == pytest.approx(np.percentile(error, 95))
        assert frame["max_error_px"] == pytest.approx(error.max())


def test_cpu_fallback_and_a_route_without_carryover_do_not_count_as_gpu_success(frames):
    _, meta, _ = frames
    meta["cpu_fallback"] = True
    with pytest.raises(RuntimeError, match="switched to the CPU"):
        check.measure_installation()
    meta["cpu_fallback"] = False
    meta["provider_record"]["stateful"]["mode"] = "fixed"
    with pytest.raises(RuntimeError, match="incremental initial guess session"):
        check.measure_installation()
    meta["provider_record"]["stateful"]["mode"] = "carryover"
    meta["capability_key"] = "icgn:bspline5"
    with pytest.raises(RuntimeError, match="incremental initial guess route"):
        check.measure_installation()
    meta["capability_key"] = "carryover:icgn:bspline5"
    meta["provider_record"]["carryover"]["frames"] = 1
    with pytest.raises(RuntimeError, match="every frame"):
        check.measure_installation()


@pytest.mark.parametrize("damage, message", [
    (lambda r: r.u.__setitem__((slice(0, 1), slice(None)), np.nan), "valid points"),
    (lambda r: r.v.__iadd__(0.06), "median_v_px"),
    (lambda r: r.u.__setitem__((slice(0, 2), slice(None)), r.u[:2] + 0.3), "95th-percentile"),
])
def test_a_frame_outside_the_limits_stops_the_check(frames, damage, message):
    results, _, _ = frames
    damage(results[1])
    with pytest.raises(ValueError, match=message):
        check.measure_installation()
    damaged = check.frame_statistics(results[1], *CHECK.shifts_px[1])
    assert any(message in reason for reason in gpu_installation_frame_failures(damaged, 1))


def test_no_valid_point_is_reported_without_statistics(frames):
    results, _, _ = frames
    results[0].u[:] = np.nan
    with pytest.raises(ValueError, match="No measured displacement"):
        check.measure_installation()


def test_fixture_images_are_shifted_exactly_as_specified():
    from scipy import ndimage

    reference, targets = gpu_installation_images(CHECK.shifts_px, size=CHECK.image_size)
    again, _ = gpu_installation_images(CHECK.shifts_px, size=CHECK.image_size)
    np.testing.assert_array_equal(reference, again)
    assert reference.dtype == np.float32 and reference.shape == (256, 256)
    for image in (reference, *targets):
        assert image.dtype == np.float32 and image.shape == reference.shape
        assert 0.05 < float(image.min()) and float(image.max()) < 0.95
    # An integer shift of the periodic field is an exact roll: (x + 4, y + 3) holds (x, y).
    rolled_reference, (rolled,) = gpu_installation_images(((4, 3),), size=CHECK.image_size)
    np.testing.assert_array_equal(rolled, np.roll(rolled_reference, (3, 4), axis=(0, 1)))
    spectrum = np.fft.fft2(reference.astype(np.float64))
    rows, cols = np.mgrid[40:200, 40:200].astype(np.float64)
    for (u, v), target in zip(CHECK.shifts_px, targets):
        # SciPy's Fourier shift (rows, columns) = (v, u) reproduces the image.
        shifted = np.fft.ifft2(ndimage.fourier_shift(spectrum, (v, u))).real
        assert np.abs(shifted - target).max() < 1e-5
        opposite = np.fft.ifft2(ndimage.fourier_shift(spectrum, (-v, -u))).real
        assert np.abs(opposite - target).max() > 0.1

        # A quintic spline of the image at (x + u, y + v) returns the reference at
        # (x, y); 0.1 px off the shift it does not.
        def misfit(du, dv):
            sampled = ndimage.map_coordinates(
                target.astype(np.float64), [rows + v + dv, cols + u + du],
                order=5, mode="grid-wrap")
            return float(np.abs(sampled - reference[40:200, 40:200]).mean())

        assert misfit(0.0, 0.0) < 1e-3
        assert misfit(0.1, 0.0) > 5 * misfit(0.0, 0.0)
        assert misfit(0.0, 0.1) > 5 * misfit(0.0, 0.0)


def test_cpu_analysis_of_the_fixture_meets_the_installation_limits():
    """The same route on the CPU recovers the known shifts within the GPU limits."""
    reference, targets = gpu_installation_images(CHECK.shifts_px, size=CHECK.image_size)
    params = check.installation_parameters()
    params.extra["gpu_execution"] = {"schema_version": 1, "mode": "cpu"}
    from src.core.gpu_execution import execute_frame_sequence

    outcome = execute_frame_sequence(params, reference, CHECK.roi, lambda: iter(targets), len(targets))
    assert outcome.execution_meta["actual_backend"] == "cpu"
    assert len(outcome.results) == 2
    for index, (result, (true_u, true_v)) in enumerate(zip(outcome.results, CHECK.shifts_px)):
        assert np.asarray(result.u).size == CHECK.points
        frame = check.frame_statistics(result, true_u, true_v)
        assert gpu_installation_frame_failures(frame, index) == []


def test_an_existing_partial_full_check_is_preserved_on_the_same_device(tmp_path, monkeypatch):
    final = tmp_path / "qualification.json"
    staged = tmp_path / "installation-candidate.json"
    monkeypatch.setenv("SHINARI_GPU_QUALIFICATION", str(final))
    saved = {"passed": True, "capabilities": {"parabola": False}, "runtime_fingerprint": {"device": "A"}}
    monkeypatch.setattr(check, "_qualified_product_snapshot", lambda root: (saved, None))
    def candidate(token):
        assert os.environ["SHINARI_GPU_QUALIFICATION"] == str(staged)
        return {"runtime_fingerprint": {"device": "A"}}
    monkeypatch.setattr(check.recorder, "create_installation_candidate", candidate)
    monkeypatch.setattr(check, "measure_installation", lambda: pytest.fail("existing full check should be reused"))
    assert check.check_installation(staged) == 3
    assert os.environ["SHINARI_GPU_QUALIFICATION"] == str(final)
