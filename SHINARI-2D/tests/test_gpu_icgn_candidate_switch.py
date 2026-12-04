"""CPU-only checks of competing-peak parity and the C19 qualification contract.

CUDA source checks do not establish that the generated kernel compiles or runs.
The separate GPU-terminal setup qualification remains required.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core import dic_engine, gpu_execution
from src.core.correlation_rematch import _distinct_peaks
from src.core.dic_engine import DICEngine, DICParameters
from src.gpu.provider import _icgn_worker_settings
from src.gpu.worker_client import _normalize_icgn_config
from src.gpu_worker.shinari_gpu_zncc import icgn_reference as ref
from src.gpu_worker.shinari_gpu_zncc import opencv_policy, worker
from src.gpu_worker.shinari_gpu_zncc.adapter import ZNCCIntegrationMode
from src.gpu_worker.shinari_gpu_zncc.contracts import CompactZNCCResult, ZNCCGeometry
from src.gpu_worker.shinari_gpu_zncc.cpu_backend import OpenCVCPUZNCCMatcher
from src.gpu_worker.shinari_gpu_zncc.execution import AdaptiveZNCCSession
from src.gpu_worker.shinari_gpu_zncc.fused_backend import FusedZNCCOptions, _kernel_source
from tests.icgn_candidate_support import make_wrong_peak_pair, wrong_peak_centers, WRONG_PEAK_ROI
from tests.test_gpu_icgn_engine import RESULT_FIELDS
from tests.test_gpu_qualification_record import _load_selfcheck, _load_recorder, _matrix_payload


# Only this artificial wrong-peak input uses a different gradient tolerance:
# its pasted region exposes a CPU/NumPy seed-retry rounding difference.
# The shared comparison helper and product acceptance gates stay unchanged.
Q_FLOAT64_ATOL = 1e-10
Q_FLOAT64_FIELDS = (
    "exx", "eyy", "exy", "inplane_jacobian",
    "affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy",
)


def _assert_q_equivalent(cpu, via):
    """Keep all 12 output checks; only Q's float64 gradient tolerance differs."""
    for name in RESULT_FIELDS:
        a, b = getattr(cpu, name), getattr(via, name)
        if a is None or b is None:
            assert a is b, name
            continue
        a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
        assert a.shape == b.shape and a.dtype == b.dtype, name
        if a.dtype == np.float64 and name in Q_FLOAT64_FIELDS:
            np.testing.assert_allclose(a, b, rtol=0.0, atol=Q_FLOAT64_ATOL,
                                       equal_nan=True, err_msg=name)
            np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=name)
        else:
            np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8), err_msg=name)


def _comparison_pair():
    values = {name: np.ones((1, 1), dtype=np.float64 if name in Q_FLOAT64_FIELDS else np.float32)
              for name in RESULT_FIELDS}
    return SimpleNamespace(**values), SimpleNamespace(**{name: value.copy() for name, value in values.items()})


@pytest.mark.parametrize("field", Q_FLOAT64_FIELDS)
def test_q_comparison_rejects_float64_difference_above_limit(field):
    cpu, via = _comparison_pair()
    getattr(via, field)[0, 0] += 2 * Q_FLOAT64_ATOL
    with pytest.raises(AssertionError, match=field):
        _assert_q_equivalent(cpu, via)


@pytest.mark.parametrize("field", ("displacements", "correlation", "grid_x", "grid_y"))
def test_q_comparison_rejects_one_float32_ulp(field):
    cpu, via = _comparison_pair()
    getattr(via, field)[0, 0] = np.nextafter(np.float32(1.0), np.float32(2.0))
    with pytest.raises(AssertionError, match=field):
        _assert_q_equivalent(cpu, via)


def _params(**changes):
    values = dict(method="TplMatch", subpixel_method="icgn", icgn_interp="bspline5",
                  icgn_fallback="nan", icgn_seed_retry=True, subset_size=9,
                  search_range=45, step_size=5, n_workers=1,
                  extra={"intensity_mode": "native"})
    values.update(changes)
    return DICParameters(**values)


@pytest.fixture(scope="module")
def image_q():
    reference = make_wrong_peak_pair(())[0]
    centers = wrong_peak_centers(reference)
    reference, current, truth = make_wrong_peak_pair(centers)
    return reference, current, centers, truth


class _CPUProvider:
    supports_icgn = True
    provides_affine_gradients = True

    def initialize(self, reference_image, subset_centers, params):
        config = _icgn_worker_settings(params, subset_centers)
        method, settings, grid = worker._parse_subpixel_request(
            {"subpixel_method": "icgn", "icgn": config}, len(subset_centers),
        )
        self.session = AdaptiveZNCCSession(
            reference_image, subset_centers, subset_size=params.subset_size,
            search_range=params.search_range, integration_mode=ZNCCIntegrationMode(),
            execution_mode="compatibility", cpu_workers=1,
            subpixel_method=method, icgn_settings=settings, icgn_grid_shape=grid,
        )

    def match_rows(self, current_image, *, subpixel_method):
        self.frame = self.session.process_frame(current_image, subpixel_method=subpixel_method)
        self.record = self.session.execution_record()
        return self.frame.rows

    @property
    def execution_record(self):
        return getattr(self, "record", {})

    def close(self):
        if hasattr(self, "session"):
            self.session.close()


@pytest.fixture(scope="module")
def paired_results(image_q):
    reference, current, _, _ = image_q
    cpu_engine = DICEngine(_params())
    provider = _CPUProvider()
    via_engine = DICEngine(_params(), zncc_provider=provider)
    try:
        cpu_engine.set_reference_image(reference, WRONG_PEAK_ROI)
        cpu = cpu_engine.process_frame(current)
        diagnostics = {key: value.copy() if isinstance(value, np.ndarray) else value
                       for key, value in cpu_engine.last_icgn_candidate_diagnostics.items()}
        via_engine.set_reference_image(reference, WRONG_PEAK_ROI)
        via = via_engine.process_frame(current)
        return cpu, via, diagnostics, provider
    finally:
        cpu_engine.close()
        via_engine.close()


def test_distinct_peaks_matches_the_product_rule():
    rng = np.random.default_rng(20261015)
    for i in range(200):
        response = rng.random((91, 91), dtype=np.float32)
        if i < 50:
            response[20:27, 30:37] = 1.0
        assert opencv_policy.distinct_peaks(response, 3, 3) == _distinct_peaks(response, 3)


def test_cpu_matcher_outside_max_matches_numpy_definition(image_q):
    reference, current, _, _ = image_q
    engine = DICEngine(_params())
    try:
        engine.set_reference_image(reference, WRONG_PEAK_ROI)
        centers = np.vstack((engine._backend._poi0, [[1, 1], [4, 4]]))
        # Match the source dtype; intensity conditioning is irrelevant to this
        # test of the response-map definition, and both images are float32.
        conditioned_ref = reference
    finally:
        engine.close()
    geometry = ZNCCGeometry(9, 45)
    with OpenCVCPUZNCCMatcher(conditioned_ref, centers, geometry, n_workers=1,
                             track_outside_max=True) as matcher:
        compact = matcher.match(current, return_maps=True)
    expected = np.full(len(centers), np.nan, dtype=np.float32)
    for i in np.flatnonzero(compact.valid):
        response = compact.response_maps[i].copy()
        x, y = int(compact.peak_x[i]), int(compact.peak_y[i])
        response[max(0, y-3):y+4, max(0, x-3):x+4] = -np.inf
        finite = np.isfinite(response)
        expected[i] = response[finite].max() if finite.any() else -np.inf
    assert np.array_equal(compact.outside_max, expected, equal_nan=True)
    assert compact.outside_max.dtype == np.float32 and not compact.outside_max.flags.writeable
    with OpenCVCPUZNCCMatcher(reference, centers[:1], geometry, n_workers=1) as matcher:
        assert matcher.match(current).outside_max is None
    with OpenCVCPUZNCCMatcher(reference, centers[:1], ZNCCGeometry(9, 0), n_workers=1,
                             track_outside_max=True) as matcher:
        assert np.isneginf(matcher.match(current).outside_max).all()


def test_reference_pipeline_switches_like_the_cpu_engine(paired_results):
    cpu, via, diagnostics, provider = paired_results
    state = provider.frame.result.candidate_state
    assert np.array_equal(state == 2, np.asarray(diagnostics["state"]).ravel() == 2)
    assert np.count_nonzero(state == 2) >= 6
    _assert_q_equivalent(cpu, via)
    precomp = provider.session.icgn_session.precomp
    expected_rows = ref.rows_from_result(provider.frame.result, provider.session.adapter.centers,
                                         precomp.center_x, precomp.center_y)
    np.testing.assert_array_equal(expected_rows.view(np.uint64), provider.frame.rows.view(np.uint64))


def test_provider_rows_through_engine_reproduce_candidate_switch_bits(paired_results):
    cpu, via, diagnostics, provider = paired_results
    _assert_q_equivalent(cpu, via)
    assert provider.record["icgn"]["candidate_switched"] == diagnostics["switched"]
    assert provider.record["icgn"]["candidate_triggered"] == diagnostics["triggered"]
    assert provider.record["icgn"]["candidate_switch_fingerprint"] == ref.candidate_switch_fingerprint(diagnostics["state"])


def _fake_pipeline(n=2, outside=None, **settings_changes):
    geometry = ZNCCGeometry(9, 45)
    centers = np.column_stack((np.arange(n)+60, np.full(n, 60)))
    score = np.full(n, .99, dtype=np.float32)
    compact = CompactZNCCResult(np.full(n, 45), np.full(n, 45), score,
                                np.repeat(score[:, None], 5, axis=1), np.ones(n, bool),
                                "cpu", 1, 0.0, response_bounds=np.tile([0, 91, 0, 91], (n, 1)),
                                outside_max=np.full(n, np.inf) if outside is None else outside)
    precomp = SimpleNamespace(half=4, center_x=centers[:, 0], center_y=centers[:, 1], usable=np.ones(n, bool))
    settings = ref.ICGNSettings(seed_retry=False, candidate_switch=True, **settings_changes)

    def refine(_prepared, _shape, _settings, _precomp, rows, ox, oy, initial, valid, **kwargs):
        return ref.RefineResult(np.zeros((len(rows), 6)), np.full(len(rows), .9),
                                np.ones(len(rows), np.int32),
                                np.full(len(rows), ref.STATUS_ACCEPTED_CONVERGED, np.uint8),
                                np.ones(len(rows), bool))
    return compact, geometry, centers, precomp, settings, refine


@pytest.mark.parametrize("params", [_params(icgn_interp="bspline3"), _params(icgn_seed_retry=False)])
def test_candidate_switch_is_off_for_bspline3_and_without_seed_retry(params, image_q):
    config = _icgn_worker_settings(params, np.array([[60., 60.], [65., 60.]]))
    assert config["candidate_switch"] is False
    reference, current, _centers, _truth = image_q
    provider = _CPUProvider()
    engine = DICEngine(params, zncc_provider=provider)
    try:
        engine.set_reference_image(reference, WRONG_PEAK_ROI)
        engine.process_frame(current)
        result = provider.frame.result
        assert result.candidate_switched == 0 and not result.candidate_state.any()
        assert provider.record["icgn"]["candidate_switched"] == 0
    finally:
        engine.close()


def test_settings_defaults_equal_the_engine_constants():
    settings = ref.ICGNSettings()
    for field, name in (("candidate_trigger_delta", "ICGN_CANDIDATE_TRIGGER_DELTA"),
                        ("candidate_min_zncc", "ICGN_CANDIDATE_MIN_ZNCC"),
                        ("candidate_min_gain", "ICGN_CANDIDATE_MIN_GAIN"),
                        ("candidate_limit", "ICGN_CANDIDATE_LIMIT"),
                        ("candidate_exclusion_radius", "ICGN_CANDIDATE_EXCLUSION_RADIUS")):
        assert getattr(settings, field) == getattr(dic_engine, name)
    assert settings.candidate_switch is False


def test_protocol_carries_and_validates_candidate_fields():
    config = _icgn_worker_settings(_params(), np.array([[60., 60.], [65., 60.]]))
    normalized = _normalize_icgn_config(config, 2)
    _, settings, _ = worker._parse_subpixel_request({"subpixel_method": "icgn", "icgn": normalized}, 2)
    invalid = {"candidate_switch": 1, "candidate_trigger_delta": float("nan"),
               "candidate_min_zncc": 1.01, "candidate_min_gain": -.01,
               "candidate_limit": 1, "candidate_exclusion_radius": 0}
    for key, bad in invalid.items():
        assert getattr(settings, key) == config[key]
        missing = {name: value for name, value in config.items() if name != key}
        for damaged in (missing, {**config, key: bad}):
            with pytest.raises(ValueError):
                _normalize_icgn_config(damaged, 2)
            with pytest.raises(worker._ProtocolViolation):
                worker._parse_subpixel_request({"subpixel_method": "icgn", "icgn": damaged}, 2)
        with pytest.raises(ValueError):
            replace(settings, **{key: bad})


def test_bound_slack_only_widens_the_prefilter():
    score = float(np.float32(.99))
    outside = np.array([score-.02-.5e-4, score-.02-1.5e-4], dtype=np.float32)
    compact, geometry, centers, precomp, settings, refine = _fake_pipeline(outside=outside)
    seen = []
    def candidates(rows):
        seen.extend(rows)
        return [(score, [(62, 36, score-.02001)]) for _ in rows]
    result = ref.run_fixed_reference_icgn(compact, geometry, centers, precomp, np.zeros((1, 1)),
                                         (200, 200), settings, refine=refine, candidate_fn=candidates)
    assert seen == [0]
    assert np.array_equal(result.candidate_state, np.array([0, 0], np.int8))


def test_every_prefiltered_point_is_recomputed_in_chunks():
    # All 1,000 points pass the prefilter: the GPU attempt continues and the
    # OpenCV recomputation sees every row once, in order, 100 rows per call.
    compact, geometry, centers, precomp, settings, refine = _fake_pipeline(n=1000)
    chunks, seen = [], []

    def candidates(rows):
        chunks.append(len(rows))
        seen.extend(rows.tolist())
        return [(0.99, []) for _ in rows]

    result = ref.run_fixed_reference_icgn(compact, geometry, centers, precomp, np.zeros((1, 1)),
                                         (2000, 2000), settings, refine=refine,
                                         candidate_fn=candidates)
    assert chunks == [100] * 10
    assert seen == list(range(1000))
    assert result.candidate_switched == 0 and not result.candidate_state.any()


def test_selfcheck_matrix_lists_c19_with_image_q():
    module = _load_selfcheck()
    assert len(module.MATRIX_CASES) == len(gpu_execution._QUALIFICATION_MATRIX_CASES) == 19
    assert module.MATRIX_CASES[-1] == ("C19", "icgn:bspline5", "Q", "float32", 9, 45, 5)
    assert gpu_execution._QUALIFICATION_CASE_CAPABILITY["C19"] == "icgn:bspline5"


def test_fused_outside_scan_preserves_the_winning_score_and_cross():
    kwargs = dict(tile_width=8, track_top_two=True, min_window_variance_fraction=1e-4,
                  min_safe_peak_correlation=.5, unroll_corr_at=True)
    source = _kernel_source(ZNCCGeometry(9, 45), track_outside_max=True, **kwargs)
    assert "float* __restrict__ outside_max," in source
    assert "abs(px - winning_x) <= 3 && abs(py - winning_y) <= 3" in source
    assert "float outside_value = -__int_as_float(0x7f800000);" in source
    assert source.index("shared_value[0] = winning_score;") < source.index("peak_x[subset] = px;")
    assert "peak_margin[subset]" in source and "out[4] = corr_at<true>" in source
    assert FusedZNCCOptions().track_outside_max is False


@pytest.mark.parametrize("damage", ["missing", "unequal", "five", "one_frame", "bad_count", "bad_hash"])
def test_c19_recorder_rejects_unproven_switch_sets(damage):
    module = _load_recorder()
    source = {"product_integration_hash": "a" * 64, "worker_identity": {}, "product_environment": {}}
    runtime = {"test": "cpu-only"}
    token = "a" * 32
    payload = _matrix_payload("C19", source=source, runtime=runtime, token=token)
    candidate = {**source, "runtime_fingerprint": runtime}
    assert module._matrix_report_passed("C19", payload, candidate, token) is True
    metrics = payload["metrics"]
    if damage == "missing": del metrics["candidate_switch_frames_gpu"]
    elif damage == "unequal": metrics["candidate_switch_frames_gpu"] = [dict(value, sha256="d"*64) for value in metrics["candidate_switch_frames_gpu"]]
    elif damage == "five":
        for key in ("candidate_switch_frames_cpu", "candidate_switch_frames_gpu"):
            metrics[key] = [dict(value, count=5) for value in metrics[key]]
    elif damage == "one_frame": metrics["candidate_switch_frames_gpu"] = metrics["candidate_switch_frames_gpu"][:1]
    elif damage == "bad_count": metrics["candidate_switch_frames_gpu"][0]["point_count"] = 11
    else: metrics["candidate_switch_frames_gpu"][0]["sha256"] = "z"*64
    with pytest.raises(ValueError, match="pass flag disagrees"):
        module._matrix_report_passed("C19", payload, candidate, token)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_distinct_peaks_matches_product_for_ties_edges_and_nonfinite_values(dtype):
    # Exercise the topology and row-major tie order, independently of the
    # OpenCV implementation, against the unchanged SciPy product rule.
    responses = [
        np.array([[0.5]]),
        np.array([[1., np.nan, 1., -np.inf, np.inf, 1., 1.]]),
        np.array([[1., np.nan, 1., -np.inf, np.inf, 1., 1.]]).T,
        np.full((9, 12), np.nan),
        np.full((9, 12), 0.5),
        np.array([[1., 0., 0., 0., 0., 0., 1.],
                  [0., 1., 0., 0., 0., 1., 0.],
                  [0., 0., 1., 0., 1., 0., 0.],
                  [0., 0., 0., np.nan, 0., 0., 0.]]),
    ]
    rng = np.random.default_rng(20261017)
    for i in range(300):
        shape = (int(rng.integers(1, 100)), int(rng.integers(1, 100)))
        response = rng.random(shape, dtype=np.float32)
        if i % 3 == 0:
            response = np.round(response * 8) / 8
        if i % 5 == 0:
            response[rng.random(shape) < 0.05] = np.nan
        if i % 7 == 0:
            response[:3, :3] = 1.0
        responses.append(response)
    for response in responses:
        # Reversed columns additionally exercise non-contiguous inputs.
        response = np.asarray(response, dtype=dtype)[:, ::-1]
        for limit in (1, 2, 3, 5):
            assert opencv_policy.distinct_peaks(response, limit, 3) == _distinct_peaks(
                response, limit,
            )


def test_gpu_reference_keeps_the_best_candidate_not_the_first_accepted():
    compact, geometry, centers, precomp, settings, _refine = _fake_pipeline(n=1)

    def candidates(rows):
        # Integer rank 2 is refined first, but rank 3 has the best final ZNCC.
        return [(0.99, [(62, 36, 0.985), (30, 60, 0.98)]) for _ in rows]

    def refine(_prepared, _shape, _settings, _precomp, rows, ox, oy,
               initial, valid, **kwargs):
        n = len(rows)
        zncc = np.array([0.991, 0.996]) if n == 2 else np.full(n, 0.9)
        return ref.RefineResult(
            np.zeros((n, 6)), zncc, np.ones(n, np.int32),
            np.full(n, ref.STATUS_ACCEPTED_CONVERGED, np.uint8), np.ones(n, bool),
        )

    result = ref.run_fixed_reference_icgn(
        compact, geometry, centers, precomp, np.zeros((1, 1)),
        (200, 200), settings, refine=refine, candidate_fn=candidates,
    )
    assert result.candidate_state.tolist() == [2]
    assert float(result.zncc[0]) == pytest.approx(0.996)
    assert (result.origin_x[0], result.origin_y[0]) == (45.0, 75.0)


def test_integer_candidates_match_the_cpu_rule_on_noise():
    rng = np.random.default_rng(20261017)
    reference = rng.random((220, 220), dtype=np.float32)
    current = rng.random((220, 220), dtype=np.float32)
    geometry = ZNCCGeometry(9, 20)
    xs, ys = np.meshgrid(np.arange(40, 181, 10), np.arange(40, 181, 10))
    centers = np.column_stack((xs.ravel(), ys.ravel())).astype(np.float64)
    half, sr = geometry.half, geometry.search_range
    peak_x, peak_y, bounds, expected = [], [], [], []
    for cx, cy in centers.astype(int):
        template = reference[cy-half:cy+half+1, cx-half:cx+half+1]
        response = cv2.matchTemplate(
            current[cy-half-sr:cy+half+sr+1, cx-half-sr:cx+half+sr+1],
            template, cv2.TM_CCOEFF_NORMED,
        )
        _, _, _, (mx, my) = cv2.minMaxLoc(response)
        peak_x.append(mx)
        peak_y.append(my)
        bounds.append((0, response.shape[1], 0, response.shape[0]))
        expected.append((float(response[my, mx]), [
            (x, y, float(response[y, x]))
            for x, y in _distinct_peaks(response, limit=3)
            if max(abs(x - mx), abs(y - my)) > 3
        ][:2]))
    got = opencv_policy.integer_candidates(
        reference, current, centers, geometry, np.arange(len(centers)),
        np.array(peak_x), np.array(peak_y), np.array(bounds),
        limit=3, exclusion_radius=3,
    )
    assert got == expected


def test_worker_candidate_switch_runs_without_scipy(image_q, tmp_path):
    # The product environment imports SciPy; the separately installed worker
    # does not have it. Use a fresh process, block SciPy before worker imports,
    # and exercise real image matching/refinement, not a stubbed peak helper.
    reference, current, targets, truth = image_q
    engine = DICEngine(_params())
    try:
        engine.set_reference_image(reference, WRONG_PEAK_ROI)
        backend = engine._backend
        payload = tmp_path / "q_worker_input.npz"
        np.savez(
            payload, reference=backend._ref,
            current=backend.prepare_matching_frame(current),
            centers=backend._poi0, targets=np.asarray(targets),
            truth=np.asarray(truth),
        )
    finally:
        engine.close()
    worker_root = Path(__file__).resolve().parents[1] / "src" / "gpu_worker"
    script = textwrap.dedent('''
        import importlib.abc
        import sys

        class NoSciPy(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "scipy" or fullname.startswith("scipy."):
                    raise ModuleNotFoundError("SciPy is unavailable in the GPU worker")
                return None

        sys.meta_path.insert(0, NoSciPy())
        try:
            import scipy.ndimage
        except ModuleNotFoundError as exc:
            assert "unavailable in the GPU worker" in str(exc)
        else:
            raise AssertionError("SciPy import was not blocked")
        sys.path.insert(0, sys.argv[1])
        import numpy as np
        from shinari_gpu_zncc.adapter import ZNCCIntegrationMode
        from shinari_gpu_zncc.execution import AdaptiveZNCCSession
        from shinari_gpu_zncc.icgn_reference import ICGNSettings

        with np.load(sys.argv[2], allow_pickle=False) as data:
            reference = data["reference"]
            current = data["current"]
            centers = data["centers"]
            targets = data["targets"]
            truth = data["truth"]
        settings = ICGNSettings(interpolation="bspline5", candidate_switch=True)
        with AdaptiveZNCCSession(
            reference, centers, subset_size=9, search_range=45,
            integration_mode=ZNCCIntegrationMode(), execution_mode="compatibility",
            cpu_workers=1, subpixel_method="icgn", icgn_settings=settings,
        ) as session:
            frame = session.process_frame(current, subpixel_method="icgn")
            indices = [int(np.flatnonzero(np.all(centers == target, axis=1))[0])
                       for target in targets]
            assert np.all(frame.result.candidate_state[indices] == 2)
            assert frame.result.candidate_switched >= 6
            error = np.linalg.norm(frame.rows[indices, 1:3] - truth, axis=1)
            assert np.all(error < 0.1), error
            assert session.execution_record()["icgn"]["candidate_switched"] >= 6
        assert not any(name == "scipy" or name.startswith("scipy.")
                       for name in sys.modules)
        print("SciPy-free worker candidate switches:", frame.result.candidate_switched)
    ''')
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script, str(worker_root), str(payload)],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "SciPy-free worker candidate switches:" in completed.stdout


def test_worker_rejects_candidate_switch_for_bspline3_even_when_requested():
    compact, geometry, centers, precomp, settings, refine = _fake_pipeline(
        interpolation="bspline3",
    )
    assert settings.candidate_switch is True
    result = ref.run_fixed_reference_icgn(
        compact, geometry, centers, precomp, np.zeros((1, 1)),
        (200, 200), settings, refine=refine,
        candidate_fn=lambda rows: pytest.fail("bspline3 must not search other peaks"),
    )
    assert result.candidate_switched == 0 and not result.candidate_state.any()


@pytest.mark.parametrize("valid_count,chunk", [(300, 64), (1000, 100)])
@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("switch", [True, False])
def test_recomputation_chunk_uses_ten_percent_and_floor_64(valid_count, chunk, offset, switch):
    count = chunk + offset
    assert ref.candidate_recompute_chunk(valid_count) == chunk
    outside = np.full(valid_count, -np.inf, dtype=np.float32)
    outside[:count] = np.inf
    compact, geometry, centers, precomp, settings, _refine = _fake_pipeline(
        n=valid_count, outside=outside,
    )
    chunks, seen = [], []
    last = count - 1

    def candidates(rows):
        chunks.append(len(rows))
        seen.extend(rows.tolist())
        # Only the last prefiltered point, in the last chunk, has a
        # competing peak; the chunking must not drop it.
        return [(0.99, [(62, 36, 0.985)] if int(i) == last else []) for i in rows]

    def refine(_prepared, _shape, _settings, _precomp, rows, ox, oy, initial, valid, **kwargs):
        n = len(rows)
        # The first pass gives 0.9; the competing peak 0.996 (switch) or 0.95.
        zncc = np.full(n, 0.9) if n == valid_count else np.full(n, 0.996 if switch else 0.95)
        return ref.RefineResult(np.zeros((n, 6)), zncc, np.ones(n, np.int32),
                                np.full(n, ref.STATUS_ACCEPTED_CONVERGED, np.uint8),
                                np.ones(n, bool))

    result = ref.run_fixed_reference_icgn(
        compact, geometry, centers, precomp, np.zeros((1, 1)),
        (2000, 2000), settings, refine=refine, candidate_fn=candidates,
    )
    assert chunks == ([count] if offset <= 0 else [chunk, 1])
    assert seen == list(range(count))
    expected = np.zeros(valid_count, np.int8)
    expected[last] = 2 if switch else 1
    np.testing.assert_array_equal(result.candidate_state, expected)
    assert result.candidate_triggered == 1
    assert result.candidate_switched == int(switch)


def _noise_candidate_inputs():
    rng = np.random.default_rng(20261122)
    reference = rng.random((220, 220), dtype=np.float32)
    current = rng.random((220, 220), dtype=np.float32)
    geometry = ZNCCGeometry(9, 20)
    xs, ys = np.meshgrid(np.arange(40, 181, 10), np.arange(40, 181, 10))
    centers = np.column_stack((xs.ravel(), ys.ravel())).astype(np.float64)
    half, sr = geometry.half, geometry.search_range
    templates, peak_x, peak_y, bounds = [], [], [], []
    for cx, cy in centers.astype(int):
        template = reference[cy-half:cy+half+1, cx-half:cx+half+1]
        templates.append(template)
        response = cv2.matchTemplate(
            current[cy-half-sr:cy+half+sr+1, cx-half-sr:cx+half+sr+1],
            template, cv2.TM_CCOEFF_NORMED,
        )
        _, _, _, (mx, my) = cv2.minMaxLoc(response)
        peak_x.append(mx)
        peak_y.append(my)
        bounds.append((0, response.shape[1], 0, response.shape[0]))
    return (reference, current, centers, geometry, np.asarray(templates),
            np.array(peak_x), np.array(peak_y), np.array(bounds))


@pytest.mark.parametrize("chunk", [1, 7])
@pytest.mark.parametrize("function", ["integer_candidates", "seeded_integer_candidates"])
def test_real_candidate_functions_give_the_same_rows_in_chunks(monkeypatch, chunk, function):
    """Each row is computed on its own: chunked calls join to the single call."""
    reference, current, centers, geometry, templates, peak_x, peak_y, bounds = \
        _noise_candidate_inputs()
    if function == "integer_candidates":
        compute = lambda rows: opencv_policy.integer_candidates(
            reference, current, centers, geometry, rows, peak_x, peak_y, bounds,
            limit=3, exclusion_radius=3)
    else:
        search = centers.astype(np.int64)
        compute = lambda rows: opencv_policy.seeded_integer_candidates(
            current, templates, search, geometry, rows, peak_x, peak_y, bounds,
            limit=3, exclusion_radius=3)
    rows = np.arange(len(centers))
    whole = compute(rows)
    assert any(candidates for _rank1, candidates in whole)
    monkeypatch.setattr(ref, "CANDIDATE_RECOMPUTE_CHUNK_MIN", chunk)
    monkeypatch.setattr(ref, "CANDIDATE_RECOMPUTE_CHUNK_FRACTION", 0.0)
    calls = []

    def counted(part):
        calls.append(len(part))
        return compute(part)

    assert ref.recompute_candidates_in_chunks(counted, rows, len(rows)) == whole
    assert len(calls) == -(-len(rows) // chunk) and max(calls) == chunk


def test_one_point_chunks_switch_like_the_cpu_engine(monkeypatch, image_q, paired_results):
    """Image Q with one point per OpenCV call gives the default rows and the CPU switches."""
    _cpu_default, _via_default, _diagnostics, default_provider = paired_results
    reference, current, _, _ = image_q
    monkeypatch.setattr(ref, "CANDIDATE_RECOMPUTE_CHUNK_MIN", 1)
    monkeypatch.setattr(ref, "CANDIDATE_RECOMPUTE_CHUNK_FRACTION", 0.0)
    original = ref.recompute_candidates_in_chunks
    calls = []

    def spy(compute, rows, count):
        def counted(part):
            calls.append(len(part))
            return compute(part)
        return original(counted, rows, count)

    monkeypatch.setattr(ref, "recompute_candidates_in_chunks", spy)
    cpu_engine = DICEngine(_params())
    provider = _CPUProvider()
    via_engine = DICEngine(_params(), zncc_provider=provider)
    try:
        cpu_engine.set_reference_image(reference, WRONG_PEAK_ROI)
        cpu = cpu_engine.process_frame(current)
        state_cpu = np.asarray(cpu_engine.last_icgn_candidate_diagnostics["state"]).ravel()
        via_engine.set_reference_image(reference, WRONG_PEAK_ROI)
        via = via_engine.process_frame(current)
    finally:
        cpu_engine.close()
        via_engine.close()
    assert len(calls) >= 2 and set(calls) == {1}
    state = provider.frame.result.candidate_state
    np.testing.assert_array_equal(state, default_provider.frame.result.candidate_state)
    np.testing.assert_array_equal(state == 2, state_cpu == 2)
    np.testing.assert_array_equal(state >= 1, state_cpu >= 1)
    assert np.count_nonzero(state == 2) >= 6
    np.testing.assert_array_equal(provider.frame.rows.view(np.uint64),
                                  default_provider.frame.rows.view(np.uint64))
    _assert_q_equivalent(cpu, via)


def test_provider_disables_candidate_switch_for_progressive_subsets():
    centers = np.array([[60., 60.], [65., 60.]])
    assert _icgn_worker_settings(_params(), centers)["candidate_switch"] is True
    params = _params(extra={"intensity_mode": "native", "progressive_subset": {
        "enabled": True, "start_subset_size": 21, "subset_step": 4,
        "refine_search_radii": [4, 8, 12],
    }})
    config = _icgn_worker_settings(params, centers)
    assert config["candidate_switch"] is False
    assert config["seed_retry"] is False


def test_image_edge_clipped_responses_match_cpu_switches_and_outputs(image_q):
    reference, current, _centers, _truth = image_q
    roi = (0, 0, 384, 384)
    cpu_engine = DICEngine(_params())
    provider = _CPUProvider()
    via_engine = DICEngine(_params(), zncc_provider=provider)
    try:
        cpu_engine.set_reference_image(reference, roi)
        poi = cpu_engine._backend._poi0.copy()
        cpu = cpu_engine.process_frame(current)
        state_cpu = np.asarray(cpu_engine.last_icgn_candidate_diagnostics["state"]).ravel()
        via_engine.set_reference_image(reference, roi)
        via = via_engine.process_frame(current)
        state_worker = np.asarray(provider.frame.result.candidate_state).ravel()
        half, radius = 4, 45
        height, width = reference.shape
        clipped = ((poi[:, 0] - half - radius < 0)
                   | (poi[:, 0] + half + radius + 1 > width)
                   | (poi[:, 1] - half - radius < 0)
                   | (poi[:, 1] + half + radius + 1 > height))
        assert clipped.any()
        assert np.any((state_cpu == 2) & clipped), "exercise a switch at a clipped response"
        np.testing.assert_array_equal(state_cpu == 2, state_worker == 2)
        np.testing.assert_array_equal(state_cpu >= 1, state_worker >= 1)
        _assert_q_equivalent(cpu, via)
    finally:
        cpu_engine.close()
        via_engine.close()
