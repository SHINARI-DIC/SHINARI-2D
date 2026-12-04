"""Progressive scheduling/policy checks; CUDA acceptance is an explicit opt-in.

Run CUDA checks with SHINARI_TEST_CUDA=1 in the isolated worker environment.
CPU orchestration tests never claim CUDA numerical acceptance.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend
from src.core import gpu_execution as ge
from src.core.progressive_dic import match_progressive_point
from src.gpu_worker.shinari_gpu_zncc.contracts import CompactZNCCResult, ZNCCGeometry
from src.gpu_worker.shinari_gpu_zncc.progressive_backend import (
    ProgressiveZNCCSession, normalize_progressive_config,
)


CONFIG = {"subset_sequence": [33, 29, 27], "refine_search_radii": [4, 8, 12]}


def _params(method="parabola", interp="bspline5", **kwargs):
    return DICParameters(subset_size=27, search_range=20, step_size=18,
        subpixel_method=method, icgn_interp=interp, n_workers=1,
        extra={"progressive_subset": {"enabled": True, "start_subset_size": 33,
            "subset_step": 4, "refine_search_radii": [4, 8, 12]}}, **kwargs)


@pytest.mark.parametrize("bad", [
    {"subset_sequence": [33, 28, 27], "refine_search_radii": [4, 8, 12]},
    {"subset_sequence": [33, 27], "refine_search_radii": [8, 4]},
    {"subset_sequence": [33, 27], "refine_search_radii": [4, 24]},
    {"subset_sequence": [33, 29], "refine_search_radii": [4]},
    {"subset_sequence": [33, 27], "refine_search_radii": [True]},
])
def test_wire_config_refuses_ambiguous_or_unbounded_searches(bad):
    with pytest.raises(ValueError):
        normalize_progressive_config(bad, 27, 20)


def test_progressive_qualification_requires_its_own_capability():
    params = _params()
    assert ge.gpu_capability_key(params) == "progressive:parabola"
    payload = {"capabilities": {"parabola": True}}
    assert not ge._qualification_covers(payload, params)
    payload["capabilities"]["progressive:parabola"] = True
    assert ge._qualification_covers(payload, params)
    assert not any(key == "setting_progressive" for key, _ in
        ge._unsupported_setting_reasons(params, np.zeros((128, 128), np.float32), 1))


def test_progressive_capacity_uses_global_workspace_for_large_capture_geometry():
    params = _params()
    params.search_range = 50
    params.extra["progressive_subset"]["start_subset_size"] = 85
    reasons = ge._unsupported_setting_reasons(params, np.zeros((200, 200), np.float32), 1)
    assert not any(key == "geometry" for key, detail in reasons)


def _compact(n, valid=None):
    if valid is None:
        valid = np.ones(n, bool)
    return CompactZNCCResult(peak_x=np.full(n, 20), peak_y=np.full(n, 20),
        score=np.ones(n, np.float32), cross=np.ones((n, 5), np.float32), valid=valid,
        actual_device="cuda:0", chunk_size=n, kernel_ms=1, algorithm="cupy-fused-shared",
        response_bounds=np.tile([0, 41, 0, 41], (n, 1)))


def test_scheduler_expands_only_boundary_and_keeps_larger_result():
    # Three independent points: one expands 4->8->12, one fails capture
    # bounds at radius4 and retains33, one completes without expansion.
    session = ProgressiveZNCCSession.__new__(ProgressiveZNCCSession)
    session.centers = np.array([[50, 50], [70, 50], [90, 50]], dtype=np.float64)
    session.progressive_config = CONFIG
    session.geometry = ZNCCGeometry(27, 20)
    session.subpixel_method = "parabola"
    session.reference = np.zeros((160, 160), np.float32)
    session.image_edge_policy = "one_sided"
    session.last_progressive = {}
    calls = []
    def stage(current, size, radius, seed, active):
        calls.append((size, radius, active.copy(), seed.copy()))
        accepted = active.copy()
        boundary = np.zeros(3, bool)
        reason = np.full(3, "ok", object)
        if size == 29:
            if radius < 12:
                accepted[0] = False
                boundary[0] = active[0]
            accepted[1] = False
            reason[1] = "local_search_exceeds_capture_bounds"
        return _compact(3), accepted, boundary, np.full((3, 2), 2.25), reason
    session._stage = stage
    matcher = SimpleNamespace(match_seeded=lambda *args, **kwargs: _compact(3, np.zeros(3, bool)))
    session.adapter = SimpleNamespace(matcher=matcher)
    frame = session._process_progressive(session.reference)
    assert [(s, r) for s, r, *_ in calls] == [(33, 20), (29, 4), (29, 8), (29, 12), (27, 4)]
    np.testing.assert_array_equal(calls[2][2], [True, False, False])
    np.testing.assert_array_equal(calls[3][2], [True, False, False])
    np.testing.assert_array_equal(calls[4][2], [True, False, True])
    assert session.last_progressive["selected_subset_sizes"] == [27, 33, 27]
    assert session.last_progressive["diagnostics"]["boundary_expansion_count"] == 2
    assert session.last_progressive["diagnostics"]["intermediate_subset_return_count"] == 1
    assert frame.accepted_count == 3


def test_seed_rounding_is_of_reference_center_plus_seed():
    session = ProgressiveZNCCSession.__new__(ProgressiveZNCCSession)
    session.centers = np.array([[51, 50], [52, 50]], dtype=np.float64)
    session.geometry = ZNCCGeometry(27, 20)
    session.subpixel_method = "parabola"
    geometry = ZNCCGeometry(27, 4)
    result = CompactZNCCResult(
        peak_x=np.full(2, 4), peak_y=np.full(2, 4), score=np.ones(2, np.float32),
        cross=np.ones((2, 5), np.float32), valid=np.ones(2, bool), actual_device="cuda:0",
        chunk_size=2, kernel_ms=1)
    session.stage_matchers = {(27, 4): SimpleNamespace(geometry=geometry,
        match_seeded=lambda *args: result)}
    session.stage_texture = {(27, 4): np.ones(2, bool)}
    _, accepted, _, displacement, _ = session._stage(
        np.zeros((160, 160), np.float32), 27, 4, np.array([[.5, 0], [.5, 0]]), np.ones(2, bool))
    assert accepted.all()
    np.testing.assert_array_equal(displacement[:, 0], [1, 0])


def test_stage_checks_image_domain_before_template_texture():
    session = ProgressiveZNCCSession.__new__(ProgressiveZNCCSession)
    # Point0 cannot extract the larger reference template; point1 has a
    # reference template but not a full search; point2 is actually flat.
    session.centers = np.array([[13, 60], [30, 60], [60, 60]], dtype=np.float64)
    session.geometry = ZNCCGeometry(27, 20)
    session.subpixel_method = "parabola"
    geometry = ZNCCGeometry(33, 20)
    compact = _compact(3, np.zeros(3, bool))
    session.stage_matchers = {(33, 20): SimpleNamespace(geometry=geometry,
        match_seeded=lambda *args: compact)}
    session.stage_texture = {(33, 20): np.zeros(3, bool)}
    _, accepted, _, _, reasons = session._stage(
        np.zeros((160, 160), np.float32), 33, 20, np.zeros((3, 2)), np.ones(3, bool))
    assert not accepted.any()
    np.testing.assert_array_equal(reasons, ["full_search_domain_outside_image",
        "full_search_domain_outside_image", "reference_subset_is_flat"])


def test_stage_checks_capture_bounds_before_domain_and_texture():
    session = ProgressiveZNCCSession.__new__(ProgressiveZNCCSession)
    session.centers = np.array([[13, 60]], dtype=np.float64)
    session.geometry = ZNCCGeometry(27, 20)
    session.subpixel_method = "parabola"
    geometry = ZNCCGeometry(33, 4)
    compact = _compact(1, np.zeros(1, bool))
    session.stage_matchers = {(33, 4): SimpleNamespace(geometry=geometry,
        match_seeded=lambda *args: compact)}
    session.stage_texture = {(33, 4): np.zeros(1, bool)}
    _, accepted, _, _, reasons = session._stage(
        np.zeros((160, 160), np.float32), 33, 4, np.array([[19, 0]]), np.ones(1, bool))
    assert not accepted.any()
    assert reasons[0] == "local_search_exceeds_capture_bounds"


@pytest.mark.skipif(os.environ.get("SHINARI_TEST_CUDA") != "1", reason="explicit isolated CUDA run required")
def test_seeded_match_restores_default_session_with_sparse_large_indices():
    import cv2
    from src.gpu_worker.shinari_gpu_zncc.fused_backend import CupyFusedZNCCMatcher, FusedZNCCOptions
    rng = np.random.default_rng(1031)
    reference = cv2.GaussianBlur(rng.normal(0, 1, (128, 128)).astype(np.float32), (0, 0), .7)
    current = cv2.warpAffine(reference, np.float32([[1, 0, 3], [0, 1, -2]]),
        (128, 128), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    # Large original indices need to map to packed local template indices;
    # duplicate centers keep the fixture small and the expected match exact.
    centers = np.tile([[40., 40.], [60., 40.], [80., 40.],
                       [40., 80.], [60., 80.], [80., 80.]], (512, 1))
    active = np.zeros(len(centers), bool)
    active[[0, 1023, 2048, 3071]] = True
    seed = np.zeros_like(centers)
    seed[active] = (1, -1)
    with CupyFusedZNCCMatcher(reference, centers, ZNCCGeometry(27, 12),
            options=FusedZNCCOptions(threads_per_block=512)) as matcher:
        before = matcher.match(current)
        staged = matcher.match_seeded(current, seed, active)
        np.testing.assert_array_equal(staged.valid, active)
        np.testing.assert_array_equal(staged.peak_x[active], np.full(4, 14))
        np.testing.assert_array_equal(staged.peak_y[active], np.full(4, 11))
        after = matcher.match(current)
        for name in ("valid", "peak_x", "peak_y", "score", "cross", "response_bounds"):
            np.testing.assert_array_equal(getattr(after, name), getattr(before, name))
        assert matcher.n_valid == len(centers)
        np.testing.assert_array_equal(matcher.valid_indices, np.arange(len(centers)))


@pytest.mark.skipif(os.environ.get("SHINARI_TEST_CUDA") != "1", reason="explicit isolated CUDA run required")
@pytest.mark.parametrize("method,interp", [("parabola", "bspline3"), ("gaussian", "bspline3"),
    ("icgn", "bspline3"), ("icgn", "bspline5")])
def test_actual_cuda_progressive33_to27_matches_cpu(method, interp):
    import cv2
    from src.gpu.provider import create_accelerated_engine, execution_record
    rng = np.random.default_rng(1013)
    ref = cv2.GaussianBlur(rng.normal(0, 1, (160, 160)).astype(np.float32), (0, 0), .7)
    cur = cv2.warpAffine(ref, np.array([[1, 0, 2.25], [0, 1, -1.75]], np.float32),
        (160, 160), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    params = _params(method, interp)
    cpu = DICEngine(params)
    gpu = create_accelerated_engine(params, frame_count=1, timeout_s=120)
    try:
        cpu.set_reference_image(ref, (32, 32, 96, 96))
        gpu.set_reference_image(ref, (32, 32, 96, 96))
        expected, actual = cpu.process_frame(cur), gpu.process_frame(cur)
        np.testing.assert_array_equal(np.isfinite(actual.displacements), np.isfinite(expected.displacements))
        np.testing.assert_allclose(actual.displacements, expected.displacements, atol=.01, equal_nan=True)
        np.testing.assert_array_equal(actual.progressive_subset_size, expected.progressive_subset_size)
        assert actual.progressive_diagnostics == expected.progressive_diagnostics
        record = execution_record(gpu)
        assert record["progressive"]["numerical_device"] == "cuda"
        assert record["last_algorithm"] == "cupy-fused-shared"
    finally:
        cpu.close()
        gpu.close()


@pytest.mark.skipif(os.environ.get("SHINARI_TEST_CUDA") != "1", reason="explicit isolated CUDA run required")
@pytest.mark.parametrize("radius,size,roi", [(20, 160, (32, 32, 96, 96)),
    (50, 256, (64, 64, 128, 128))])
def test_actual_cuda_float32_bspline5_progressive33_to27_analytic_truth(radius, size, roi):
    """Independent scene samples avoid interpolation bias in generated truth.

    The CPU must meet the unchanged truth bound before the GPU is evaluated.
    The R50 case also exercises the largest capture kernel and seeded stages.
    """
    from tests.icgn_truth_support import TruthImageGenerator, TruthCase
    from src.gpu.provider import create_accelerated_engine, execution_record
    generator = TruthImageGenerator((size, size), seed=1013)
    ref = generator.reference_float.astype(np.float32)
    cur = generator.current_float(TruthCase.make_translation(2.25, -1.75)).astype(np.float32)
    params = _params("icgn", "bspline5")
    params.search_range = radius
    cpu = DICEngine(params)
    gpu = None
    try:
        cpu.set_reference_image(ref, roi)
        expected = cpu.process_frame(cur)
        def assert_truth(result):
            assert np.isfinite(result.displacements).all()
            error = np.hypot(result.displacements[..., 0] - 2.25,
                             result.displacements[..., 1] + 1.75)
            assert float(np.max(error)) < .1
        assert_truth(expected)
        gpu = create_accelerated_engine(params, frame_count=1, timeout_s=120)
        gpu.set_reference_image(ref, roi)
        actual = gpu.process_frame(cur)
        assert_truth(actual)
        np.testing.assert_allclose(actual.displacements, expected.displacements, atol=.01)
        np.testing.assert_array_equal(actual.progressive_subset_size, expected.progressive_subset_size)
        assert actual.progressive_diagnostics == expected.progressive_diagnostics
        assert np.all(actual.progressive_subset_size == 27)
        record = execution_record(gpu)
        assert record["progressive"]["numerical_device"] == "cuda"
        assert record["icgn"]["actual_device"].startswith("cuda:")
        assert record["icgn"]["interpolation"] == "bspline5"
    finally:
        cpu.close()
        if gpu is not None:
            gpu.close()


# ---------------------------------------------------------------------------
# Progressive reduction with the incremental initial guess (1.20.0). The GPU
# plan follows its own capability key (schema 10).
# ---------------------------------------------------------------------------
# The reason of 1.20.0 to 1.24.1, kept for their execution records.
COMBINED_REASON = "段階的解析と［逐次初期値更新］の併用はGPUの対象外です。"


def _combined(method="icgn", interp="bspline5", mode=None, **gpu_settings):
    params = _params(method, interp, fixed_reference_carryover=True)
    if mode is not None:
        params.extra["gpu_execution"] = dict(schema_version=1, mode=mode,
                                             numerical_mode="fast", fused_threads=512,
                                             **gpu_settings)
    return params


def _combination_record(failed_case=None):
    """A valid final record; a failed case withdraws every key that needs it."""
    from tests.test_gpu_capabilities import _record
    payload = _record()
    if failed_case is not None:
        payload["cases"][failed_case]["passed"] = False
        payload["capabilities"] = ge._qualification_expected_capabilities(payload["cases"])
    assert ge._validate_qualification_manifest_shape(payload) == "final"
    return payload


def _case_of(capability):
    return next(name for name, key in ge._QUALIFICATION_CASE_CAPABILITY.items()
                if key == capability)


@pytest.fixture
def isolated_gpu(monkeypatch, tmp_path):
    import sys
    from pathlib import Path
    import src.i18n as i18n
    monkeypatch.setattr(i18n, "_LANG", "ja")
    monkeypatch.setenv("SHINARI_GPU_QUALIFICATION", str(tmp_path / "qualification.json"))
    monkeypatch.delenv("SHINARI_GPU_QUALIFICATION_SELFTEST", raising=False)
    monkeypatch.setattr(ge, "_runtime_candidates", lambda root: [Path(sys.executable)])
    ge._PREFLIGHT_CACHE.clear()
    yield
    ge._PREFLIGHT_CACHE.clear()


def test_progressive_carryover_has_no_setting_reason(isolated_gpu):
    reference = np.zeros((128, 128), np.float32)
    for method in ("parabola", "gaussian", "icgn"):
        assert ge._unsupported_setting_reasons(_combined(method), reference, 10) == [], method
    # The old reason stays readable for the execution records of 1.20.0 to 1.24.1.
    assert ge.gpu_reason_kind("setting_progressive_carryover") == "caution"
    assert ge.gpu_reason_text("setting_progressive_carryover", {}) == "CPUで解析: " + COMBINED_REASON
    # Reference updates and global motion stay invalid for the CPU as well and
    # keep their own reason.
    for change in ("update_reference", "adaptive_reference", "global_motion_comp"):
        params = _combined()
        setattr(params, change, True)
        keys = [key for key, _ in ge._unsupported_setting_reasons(params, reference, 10)]
        assert keys == ["setting_progressive"], change


def test_progressive_carryover_capability_is_its_own_key(isolated_gpu):
    params = _combined()
    key = ge.gpu_capability_key(params)
    assert key == "progressive:carryover:icgn:bspline5"
    assert ge.gpu_capability_key(_combined("parabola")) == "progressive:carryover:parabola"
    quadratic = _combined()
    quadratic.icgn_shape = "quadratic"
    assert ge.gpu_capability_key(quadratic) == "progressive:carryover:quadratic:icgn:bspline5"
    assert {key, "progressive:carryover:parabola", ge.gpu_capability_key(quadratic)} <= set(
        ge.GPU_CAPABILITY_KEYS)
    # A record that qualified both features alone does not cover the combination.
    payload = {"capabilities": {name: True for name in ge.GPU_CAPABILITY_KEYS}}
    payload["capabilities"][key] = False
    assert payload["capabilities"]["progressive:icgn:bspline5"]
    assert payload["capabilities"]["carryover:icgn:bspline5"]
    assert not ge._qualification_covers(payload, params)
    payload["capabilities"][key] = True
    assert ge._qualification_covers(payload, params)
    assert ge.gpu_capability_label(key) == "段階的解析 / 逐次初期値更新 / IC-GN bspline5"


@pytest.mark.parametrize("mode", ["auto", "required"])
@pytest.mark.parametrize("method,feature", [
    ("parabola", "carryover:parabola"), ("parabola", "progressive:parabola"),
    ("icgn", "carryover:icgn:bspline5"), ("icgn", "progressive:icgn:bspline5"),
])
def test_progressive_carryover_plan_follows_its_capability(
        isolated_gpu, monkeypatch, tmp_path, mode, method, feature):
    from tests.test_gpu_capabilities import _fake_ready
    monkeypatch.setattr(ge, "_icgn_sampling_matches", lambda interpolation: True)
    params = _combined(method, mode=mode)
    key = ge.gpu_capability_key(params)
    reference = np.zeros((1024, 1024), np.uint8)
    # One single feature lacks its evidence; the other one does not stand in.
    partial = _combination_record(_case_of(feature))
    prefix, solver = feature.split(":", 1)
    other = ("carryover:" if prefix == "progressive" else "progressive:") + solver
    assert partial["capabilities"][other] and not partial["capabilities"][key]
    _fake_ready(monkeypatch, tmp_path, partial)
    if mode == "auto":
        plan = ge.plan_gpu_execution(params, reference, None, 500)
        assert (plan.backend, plan.reason_key) == ("cpu", "capability_missing")
        assert plan.reason_detail == {"capability": key}
        assert ge.gpu_capability_label(key) in plan.reason
    else:
        with pytest.raises(ge.GPURequiredUnavailableError) as error:
            ge.plan_gpu_execution(params, reference, None, 500)
        assert error.value.execution_meta["plan_reason_key"] == "capability_missing"
        assert error.value.execution_meta["plan_reason_detail"] == {"capability": key}
    # With every case passed, the same settings plan the GPU.
    _fake_ready(monkeypatch, tmp_path, _combination_record())
    plan = ge.plan_gpu_execution(params, reference, None, 500)
    assert (plan.backend, plan.reason_code) == ("gpu", "gpu_preflight_ready")


@pytest.mark.parametrize("mode", ["auto", "required"])
@pytest.mark.parametrize("method", ["parabola", "icgn"])
def test_progressive_carryover_plan_needs_its_own_case(
        isolated_gpu, monkeypatch, tmp_path, mode, method):
    """Both single features pass, the combination's own case (Q01/Q04) does not."""
    from tests.test_gpu_capabilities import _fake_ready
    monkeypatch.setattr(ge, "_icgn_sampling_matches", lambda interpolation: True)
    params = _combined(method, mode=mode)
    key = ge.gpu_capability_key(params)
    reference = np.zeros((1024, 1024), np.uint8)
    case = _case_of(key)
    assert case in ge._QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES
    partial = _combination_record(case)
    solver = key.removeprefix("progressive:carryover:")
    assert partial["capabilities"]["progressive:" + solver]
    assert partial["capabilities"]["carryover:" + solver]
    assert not partial["capabilities"][key]
    _fake_ready(monkeypatch, tmp_path, partial)
    if mode == "auto":
        plan = ge.plan_gpu_execution(params, reference, None, 500)
        assert (plan.backend, plan.reason_key) == ("cpu", "capability_missing")
        assert plan.reason_detail == {"capability": key}
    else:
        with pytest.raises(ge.GPURequiredUnavailableError) as error:
            ge.plan_gpu_execution(params, reference, None, 500)
        assert error.value.execution_meta["plan_reason_key"] == "capability_missing"
        assert error.value.execution_meta["plan_reason_detail"] == {"capability": key}


def test_explicit_provider_rejects_the_combination():
    class _Provider:
        # Declares every single feature; none of them covers the combination.
        supports_stateful = True
        supports_carryover = True
        supports_progressive = True
        supports_icgn = True

        def close(self):
            pass

    with pytest.raises(ValueError, match=r"progressive_subset\+fixed_reference_carryover"):
        OpenCVBackend(_combined(), zncc_provider=_Provider())
    # Either feature alone is still accepted by the same provider.
    carry_only = DICParameters(subset_size=27, search_range=20, step_size=18,
                               subpixel_method="icgn", fixed_reference_carryover=True)
    for params in (_params("icgn"), carry_only):
        backend = OpenCVBackend(params, zncc_provider=_Provider())
        backend.close()


def test_sequence_without_the_combination_capability_runs_on_the_cpu(
        isolated_gpu, monkeypatch, tmp_path):
    import cv2
    from tests.test_gpu_capabilities import _fake_ready
    rng = np.random.default_rng(1109)
    reference = cv2.GaussianBlur(rng.normal(0, 1, (160, 160)).astype(np.float32), (0, 0), 1.2)
    reference = (100 + 30 * reference / reference.std()).astype(np.float32)
    frames = [cv2.warpAffine(reference, np.float32([[1, 0, .7 * k], [0, 1, -.4 * k]]),
                             (160, 160), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
              for k in range(1, 4)]

    def gpu_factory(*_args, **_kwargs):
        pytest.fail("a record without the combination must not build a GPU engine")

    monkeypatch.setattr(ge, "_icgn_sampling_matches", lambda interpolation: True)
    # The progressive key passes; the carry-over key of the same solver does not.
    _fake_ready(monkeypatch, tmp_path, _combination_record(_case_of("carryover:icgn:bspline5")))
    params = _combined(mode="auto", auto_min_point_frames=0)
    outcome = ge.execute_frame_sequence(params, reference, (32, 32, 96, 96),
                                        lambda: iter(frames), len(frames),
                                        gpu_engine_factory=gpu_factory)
    meta = outcome.execution_meta
    assert meta["planned_backend"] == meta["actual_backend"] == "cpu"
    assert meta["plan_reason_key"] == "capability_missing"
    assert meta["plan_reason_detail"] == {"capability": "progressive:carryover:icgn:bspline5"}
    assert meta["capability_key"] == "progressive:carryover:icgn:bspline5"
    assert meta["gpu_attempted"] is False and meta["completed"] is True
    engine = DICEngine(_combined())
    try:
        engine.set_reference_image(reference, (32, 32, 96, 96))
        for frame, result in zip(frames, outcome.results):
            expected = engine.process_frame(frame)
            assert result.backend == "OpenCV/TplMatch+ProgressiveSubset+Carryover"
            assert expected.displacements.tobytes() == result.displacements.tobytes()
            assert result.progressive_diagnostics == expected.progressive_diagnostics
    finally:
        engine.close()


def test_sequence_with_the_combination_capability_builds_the_gpu_engine(
        isolated_gpu, monkeypatch, tmp_path):
    from tests.test_gpu_capabilities import _fake_ready
    from tests.test_gpu_execution import _FakeSequenceEngine
    monkeypatch.setattr(ge, "_icgn_sampling_matches", lambda interpolation: True)
    _fake_ready(monkeypatch, tmp_path, _combination_record())
    built = []

    def gpu_factory(params, frame_count, **_kwargs):
        built.append((ge.gpu_capability_key(params), frame_count))
        return _FakeSequenceEngine("gpu")

    def cpu_factory(*_args, **_kwargs):
        pytest.fail("GPU required must not run the qualified combination on the CPU")

    outcome = ge.execute_frame_sequence(
        _combined(mode="required"), np.zeros((160, 160), np.float32), (32, 32, 96, 96),
        lambda: iter((0, 1, 2)), 3, engine_factory=cpu_factory, gpu_engine_factory=gpu_factory)
    meta = outcome.execution_meta
    assert built == [("progressive:carryover:icgn:bspline5", 3)]
    assert outcome.results == ["gpu:0", "gpu:1", "gpu:2"]
    assert meta["planned_backend"] == meta["actual_backend"] == "gpu"
    assert meta["plan_reason_key"] == ""
    assert meta["capability_key"] == "progressive:carryover:icgn:bspline5"
    assert meta["completed"] is True
