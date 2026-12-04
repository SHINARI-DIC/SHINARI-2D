"""Schema-10 method capability records; CPU-only fake preflight evidence."""
from __future__ import annotations

import importlib.util
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src.core import gpu_execution as ge
from src.core.dic_engine import DICParameters
from tests.test_gpu_execution import _qualification_runtime_fingerprint, _qualified_params


def _params(method="parabola", interpolation="bspline5"):
    return _qualified_params("auto", subpixel_method=method, icgn_interp=interpolation,
                             icgn_fallback="nan", strain_source="icgn_affine" if method == "icgn" else "grid")


def _record(*, candidate=False):
    root = ge._project_root(_params())
    payload = {
        "schema_version": 10, "passed": not candidate, "candidate": candidate,
        "created_at": "now", "qualification_started_at_ns": 1,
        "product_integration_hash": ge._product_integration_hash(root),
        "worker_identity": ge._expected_runtime_identity(root),
        "product_environment": ge._current_product_environment(),
        "runtime_fingerprint": _qualification_runtime_fingerprint(),
        "capabilities": {key: True for key in ge.GPU_CAPABILITY_KEYS},
        "cases": {} if candidate else {name: {"sha256": "a" * 64, "passed": True} for name in (*ge._QUALIFICATION_MATRIX_CASES, *ge._QUALIFICATION_EXTRA_CASES)},
        "speed": {} if candidate else {name: {"cpu_s": 1.0, "gpu_s": 1.0, "ratio": 1.0} for name in ge._QUALIFICATION_MATRIX_CASES},
        "duration_s": 0 if candidate else 1.0,
    }
    payload["candidate_token" if candidate else "qualification_session_sha256"] = "a" * (32 if candidate else 64)
    return payload


def _fake_ready(monkeypatch, tmp_path, payload):
    record = tmp_path / "qualification.json"
    record.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("SHINARI_GPU_QUALIFICATION", str(record))
    monkeypatch.delenv("SHINARI_GPU_QUALIFICATION_SELFTEST", raising=False)
    monkeypatch.setattr(ge, "_runtime_candidates", lambda root: [Path(sys.executable)])
    monkeypatch.setattr(ge, "_load_provider_class", lambda: object)
    monkeypatch.setattr(ge, "_probe_runtime_candidate", lambda runtime, root, **kwargs: ge.GPUPreflightStatus(True, "ready", runtime_python=str(sys.executable)))
    ge._PREFLIGHT_CACHE.clear()


@pytest.fixture(autouse=True)
def _clear_cache():
    ge._PREFLIGHT_CACHE.clear()
    yield
    ge._PREFLIGHT_CACHE.clear()


def test_capability_key_of_each_method():
    assert [ge.gpu_capability_key(p) for p in (_params(), _params("gaussian"), _params("icgn", "bspline3"), _params("icgn", "bspline5"))] == ["parabola", "gaussian", "icgn:bspline3", "icgn:bspline5"]
    p = _params()
    p.subpixel_method = "other"
    assert ge.gpu_capability_key(p) == ""


def test_case_map_covers_every_matrix_case():
    assert set(ge._QUALIFICATION_CASE_CAPABILITY) == set(ge._QUALIFICATION_MATRIX_CASES) | set(ge._QUALIFICATION_PROGRESSIVE_CASES) | set(ge._QUALIFICATION_STATEFUL_CASES) | set(ge._QUALIFICATION_QUADRATIC_CASES) | set(ge._QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES)
    assert {key: list(ge._QUALIFICATION_CASE_CAPABILITY.values()).count(key) for key in ge.GPU_CAPABILITY_KEYS} == {"parabola": 6, "gaussian": 5, "icgn:bspline3": 5, "icgn:bspline5": 7,
        "progressive:parabola": 1, "progressive:gaussian": 1,
        # P03-P06 and, with IC-GN sessions of several sizes, P07-P10.
        "progressive:icgn:bspline3": 2, "progressive:icgn:bspline5": 2,
        **dict.fromkeys(ge._GPU_STATEFUL_KEYS, 1),
        **dict.fromkeys(ge._GPU_QUADRATIC_KEYS, 1),
        "progressive:quadratic:icgn:bspline3": 2, "progressive:quadratic:icgn:bspline5": 2,
        # Q01-Q06, one per combination key; the key also follows both single
        # features (_qualification_expected_capabilities).
        **dict.fromkeys((*ge._GPU_PROGRESSIVE_CARRYOVER_KEYS,
                         *ge._GPU_QUADRATIC_PROGRESSIVE_CARRYOVER_KEYS), 1)}
    assert ge._QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES == ("Q01", "Q02", "Q03", "Q04", "Q05", "Q06")
    assert [ge._QUALIFICATION_CASE_CAPABILITY[case] for case in ge._QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES] == [
        "progressive:carryover:parabola", "progressive:carryover:gaussian",
        "progressive:carryover:icgn:bspline3", "progressive:carryover:icgn:bspline5",
        "progressive:carryover:quadratic:icgn:bspline3", "progressive:carryover:quadratic:icgn:bspline5"]


def test_valid_record_is_accepted():
    payload = _record()
    assert ge._validate_qualification_manifest_shape(payload) == "final"
    assert all(ge._qualification_covers(payload, p) for p in (_params(), _params("gaussian"), _params("icgn", "bspline3"), _params("icgn", "bspline5")))


@pytest.mark.parametrize("case_id", ["stateful_transitions", "stateful_long"])
def test_stateful_safety_failure_disables_every_capability_using_that_route(case_id):
    payload = _record()
    payload["cases"][case_id]["passed"] = False
    capabilities = ge._qualification_expected_capabilities(payload["cases"])
    assert capabilities["parabola"] and capabilities["gaussian"]
    assert capabilities["progressive:parabola"] and capabilities["progressive:gaussian"]
    # The combination keys carry the carry-over state like the stateful keys.
    assert not capabilities["progressive:carryover:parabola"]
    assert all(not passed for key, passed in capabilities.items()
               if key in ge._GPU_STATEFUL_KEYS or key.startswith("progressive:carryover:")
               or "icgn:" in key)
    with pytest.raises(ValueError, match="capability does not match"):
        ge._validate_qualification_manifest_shape(payload)
    payload["capabilities"] = capabilities
    assert ge._validate_qualification_manifest_shape(payload) == "final"


def _progressive_params(method="parabola", interpolation="bspline5"):
    params = _params(method, interpolation)
    params.strain_source = "grid"
    params.extra = copy.deepcopy(params.extra)
    params.extra["progressive_subset"] = {"enabled": True, "start_subset_size": 33,
        "subset_step": 4, "refine_search_radii": [4, 8, 12]}
    return params


def test_progressive_capability_keys_are_distinct_from_base_methods():
    parameters = [_progressive_params(), _progressive_params("gaussian"),
                  _progressive_params("icgn", "bspline3"), _progressive_params("icgn", "bspline5")]
    assert [ge.gpu_capability_key(p) for p in parameters] == ["progressive:parabola",
        "progressive:gaussian", "progressive:icgn:bspline3", "progressive:icgn:bspline5"]
    assert all(ge._qualification_covers(_record(), p) for p in parameters)


def test_failed_progressive_case_keeps_its_base_method_qualified():
    payload = _record()
    payload["cases"]["P03"]["passed"] = False
    payload["capabilities"]["progressive:icgn:bspline3"] = False
    # The quadratic progressive key also needs the affine progressive one.
    payload["capabilities"]["progressive:quadratic:icgn:bspline3"] = False
    # So do the combination keys with the incremental initial guess.
    payload["capabilities"]["progressive:carryover:icgn:bspline3"] = False
    payload["capabilities"]["progressive:carryover:quadratic:icgn:bspline3"] = False
    assert ge._validate_qualification_manifest_shape(payload) == "final"
    assert ge._qualification_covers(payload, _params("icgn", "bspline3"))
    assert not ge._qualification_covers(payload, _progressive_params("icgn", "bspline3"))
    assert ge._qualification_covers(payload, _progressive_params("icgn", "bspline5"))


def test_progressive_capability_cannot_bypass_failed_base_evidence():
    payload = _record()
    payload["cases"]["C17"]["passed"] = False
    payload["capabilities"]["icgn:bspline5"] = False
    # P04 remains passed, but its base solver is unqualified.
    with pytest.raises(ValueError, match="does not match its cases"):
        ge._validate_qualification_manifest_shape(payload)


def test_old_schema5_base_only_evidence_cannot_authorize_progressive():
    payload = _record()
    payload["schema_version"] = 5
    payload["capabilities"] = {k: v for k, v in payload["capabilities"].items()
                               if not k.startswith("progressive:")}
    for case in ge._QUALIFICATION_PROGRESSIVE_CASES:
        payload["cases"].pop(case)
    with pytest.raises(ValueError):
        ge._validate_qualification_manifest_shape(payload)


def test_progressive_carryover_keys_need_both_single_features():
    cases = _record()["cases"]

    def failed(case):
        damaged = copy.deepcopy(cases)
        damaged[case]["passed"] = False
        return {key for key, passed in ge._qualification_expected_capabilities(damaged).items()
                if not passed and key.startswith("progressive:carryover:")}

    case_of = {key: name for name, key in reversed(list(ge._QUALIFICATION_CASE_CAPABILITY.items()))}
    combinations = {*ge._GPU_PROGRESSIVE_CARRYOVER_KEYS, *ge._GPU_QUADRATIC_PROGRESSIVE_CARRYOVER_KEYS}
    assert len(combinations) == 6 and combinations <= set(ge.GPU_CAPABILITY_KEYS)
    # Either single feature of the same solver withdraws the combination.
    assert failed(case_of["progressive:parabola"]) == {"progressive:carryover:parabola"}
    assert failed(case_of["carryover:gaussian"]) == {"progressive:carryover:gaussian"}
    assert failed(case_of["carryover:icgn:bspline3"]) == {
        "progressive:carryover:icgn:bspline3", "progressive:carryover:quadratic:icgn:bspline3"}
    # A quadratic combination key needs the quadratic keys of both features.
    assert failed(case_of["progressive:quadratic:icgn:bspline5"]) == {
        "progressive:carryover:quadratic:icgn:bspline5"}
    assert failed(case_of["carryover:quadratic:icgn:bspline5"]) == {
        "progressive:carryover:quadratic:icgn:bspline5"}
    # The combination's own case withdraws its key while both single
    # features pass; an affine IC-GN case also withdraws its quadratic pair.
    assert failed("Q01") == {"progressive:carryover:parabola"}
    assert failed("Q02") == {"progressive:carryover:gaussian"}
    assert failed("Q03") == {"progressive:carryover:icgn:bspline3",
                             "progressive:carryover:quadratic:icgn:bspline3"}
    assert failed("Q04") == {"progressive:carryover:icgn:bspline5",
                             "progressive:carryover:quadratic:icgn:bspline5"}
    assert failed("Q05") == {"progressive:carryover:quadratic:icgn:bspline3"}
    assert failed("Q06") == {"progressive:carryover:quadratic:icgn:bspline5"}
    for case in ge._QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES:
        damaged = copy.deepcopy(cases)
        damaged[case]["passed"] = False
        derived = ge._qualification_expected_capabilities(damaged)
        assert all(derived[key] for key in ge.GPU_CAPABILITY_KEYS
                   if not key.startswith("progressive:carryover:")), case
    # Global motion and reference updates are not part of the combination.
    for key in ("carryover:gmc:icgn:bspline5", "adaptive:icgn:bspline5", "fixed:gmc:parabola"):
        assert failed(case_of[key]) == set(), key
    # Like a stateful key, every combination key needs the state-safety cases.
    for case in ge._QUALIFICATION_STATE_SAFETY_CASES:
        assert failed(case) == combinations, case
    for key in ge._GPU_PROGRESSIVE_CARRYOVER_KEYS:
        assert ge._QUALIFICATION_SOAK_CASE[key] == ("L-icgn" if "icgn:" in key else "L-parabola")
    for key in ge._GPU_QUADRATIC_PROGRESSIVE_CARRYOVER_KEYS:
        assert ge._QUALIFICATION_SOAK_CASE[key] == "L-icgn-quadratic"
    # The derivation reads the keys in order: each follows the keys it needs.
    order = {key: index for index, key in enumerate(ge.GPU_CAPABILITY_KEYS)}
    for key in combinations:
        solver = key[len("progressive:carryover:"):]
        assert order["progressive:" + solver] < order[key]
        assert order["carryover:" + solver] < order[key]


def test_one_failed_case_fails_only_its_capability():
    payload = _record()
    payload["cases"]["C17"]["passed"] = False
    payload["capabilities"]["icgn:bspline5"] = False
    payload["capabilities"]["progressive:icgn:bspline5"] = False
    payload["capabilities"].update({k: False for k in ge._GPU_STATEFUL_KEYS if k.endswith("icgn:bspline5")})
    payload["capabilities"].update({k: False for k in ge._GPU_PROGRESSIVE_CARRYOVER_KEYS if k.endswith("icgn:bspline5")})
    payload["capabilities"].update({k: False for k in ge._GPU_QUADRATIC_KEYS if k.endswith("icgn:bspline5")})
    assert ge._validate_qualification_manifest_shape(payload) == "final"
    assert not ge._qualification_covers(payload, _params("icgn", "bspline5"))
    assert all(ge._qualification_covers(payload, p) for p in (_params(), _params("gaussian"), _params("icgn", "bspline3")))


def test_capabilities_must_follow_the_cases():
    payload = _record()
    payload["cases"]["C17"]["passed"] = False
    with pytest.raises(ValueError):
        ge._validate_qualification_manifest_shape(payload)


def test_soak_and_audit_cases_gate_their_capabilities():
    payload = _record()
    payload["cases"]["L-icgn"]["passed"] = False
    payload["capabilities"].update({"icgn:bspline3": False, "icgn:bspline5": False,
        "progressive:icgn:bspline3": False, "progressive:icgn:bspline5": False})
    payload["capabilities"].update({k: False for k in ge._GPU_STATEFUL_KEYS if "icgn:" in k})
    payload["capabilities"].update({k: False for k in ge._GPU_PROGRESSIVE_CARRYOVER_KEYS if "icgn:" in k})
    # Every quadratic key also needs its affine key.
    payload["capabilities"].update({k: False for k in ge._GPU_QUADRATIC_KEYS})
    assert ge._validate_qualification_manifest_shape(payload) == "final"
    payload = _record()
    payload["cases"]["K"]["passed"] = False
    payload["capabilities"] = dict.fromkeys(ge.GPU_CAPABILITY_KEYS, False)
    with pytest.raises(ValueError):
        ge._validate_qualification_manifest_shape(payload)


@pytest.mark.parametrize("damage", ["missing_capability", "extra_capability", "numeric_capability", "missing_case", "negative_ratio", "zero_duration", "old_schema", "old_field"])
def test_record_shape_rejections(damage):
    payload = _record()
    if damage == "missing_capability": payload["capabilities"].pop("gaussian")
    elif damage == "extra_capability": payload["capabilities"]["icgn:bicubic"] = True
    elif damage == "numeric_capability": payload["capabilities"]["gaussian"] = 1
    elif damage == "missing_case": payload["cases"].pop("C18")
    elif damage == "negative_ratio": payload["speed"]["C01"]["ratio"] = -1
    elif damage == "zero_duration": payload["duration_s"] = 0
    elif damage == "old_schema": payload["schema_version"] = 4
    else: payload["subpixel_methods"] = {}
    with pytest.raises(ValueError):
        ge._validate_qualification_manifest_shape(payload)


def test_candidate_record_shape():
    payload = _record(candidate=True)
    assert ge._validate_qualification_manifest_shape(payload) == "candidate"
    payload["cases"]["C01"] = {"sha256": "a" * 64, "passed": True}
    with pytest.raises(ValueError):
        ge._validate_qualification_manifest_shape(payload)


def test_plan_uses_the_capability(monkeypatch, tmp_path):
    payload = _record()
    payload["cases"]["C17"]["passed"] = False
    payload["capabilities"]["icgn:bspline5"] = False
    payload["capabilities"]["progressive:icgn:bspline5"] = False
    payload["capabilities"].update({k: False for k in ge._GPU_STATEFUL_KEYS if k.endswith("icgn:bspline5")})
    payload["capabilities"].update({k: False for k in ge._GPU_PROGRESSIVE_CARRYOVER_KEYS if k.endswith("icgn:bspline5")})
    payload["capabilities"].update({k: False for k in ge._GPU_QUADRATIC_KEYS if k.endswith("icgn:bspline5")})
    _fake_ready(monkeypatch, tmp_path, payload)
    reference = np.zeros((1024, 1024), dtype=np.uint8)
    plan = ge.plan_gpu_execution(_params("icgn", "bspline5"), reference, None, 100)
    assert plan.backend == "cpu" and plan.reason_key == "capability_missing"
    assert "IC-GN bspline5" in plan.reason
    assert ge.plan_gpu_execution(_params(), reference, None, 100).backend == "gpu"


def test_old_record_is_a_mismatch(monkeypatch, tmp_path):
    # Use the frozen schema-4 fixture, rather than relabelling a schema-6 record.
    payload = _schema4_baseline_record()
    _fake_ready(monkeypatch, tmp_path, payload)
    assert ge.probe_gpu_runtime(_params()).reason_key == "qualification_mismatch"


def test_check_current_ignores_capabilities(monkeypatch, tmp_path, capsys):
    payload = _record()
    payload["cases"]["C01"]["passed"] = False
    payload["capabilities"]["parabola"] = False
    payload["capabilities"]["progressive:parabola"] = False
    payload["capabilities"].update({k: False for k in ge._GPU_STATEFUL_KEYS if k.endswith("parabola")})
    payload["capabilities"]["progressive:carryover:parabola"] = False
    _fake_ready(monkeypatch, tmp_path, payload)
    path = Path(__file__).resolve().parents[1] / "scripts/gpu_qualification/check_current.py"
    spec = importlib.util.spec_from_file_location("check_current_capabilities_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["available"] is True
    assert output["capabilities"]["parabola"] is False
    assert output["reason_key"] == ""


_OLD_REPORT_NAMES = frozenset({
    "wide_fast_float64_audit.json",
    "shinari_2d_product_wide_fast.json",
    "shinari_2d_core_integration_fast.json",
    "cuda_soak_500_fast_latest.json",
    "shinari_2d_product_wide_icgn_bicubic.json",
    "shinari_2d_product_wide_icgn_bspline3.json",
    "shinari_2d_core_integration_icgn.json",
    "cuda_soak_500_icgn_bspline3_latest.json",
})

_OLD_SELF_CASES = frozenset({
    (17, 50, "parabola", 256),
    (17, 50, "parabola", 512),
    (17, 50, "gaussian", 256),
    (17, 50, "gaussian", 512),
    (21, 12, "parabola", 256),
    (21, 12, "parabola", 512),
    (21, 12, "gaussian", 256),
    (21, 12, "gaussian", 512),
    *(
        (subset, search, f"icgn:{interpolation}", 256)
        for subset, search in ((17, 50), (21, 12))
        for interpolation in ("bilinear", "bicubic", "bspline3")
    ),
})

def _schema4_baseline_record(*, candidate: bool = False) -> dict:
    project_root = ge._project_root(_params())
    primary_reports = {
        name: {"sha256": f"{index:x}" * 64, "created_at": "now"}
        for index, name in enumerate(
            sorted(_OLD_REPORT_NAMES), start=1
        )
    }
    selfchecks = {}
    if not candidate:
        for index, case in enumerate(
            sorted(_OLD_SELF_CASES), start=1
        ):
            selfchecks[f"selfcheck-{index}.json"] = {
                "sha256": f"{index:x}" * 64,
                "case": list(case),
            }
    payload = {
        "schema_version": 4,
        "passed": not candidate,
        "candidate": candidate,
        "selfcheck_passed": not candidate,
        "created_at": "now",
        "qualification_started_at_ns": 1,
        "worker_identity": ge._expected_runtime_identity(project_root),
        "product_integration_hash": ge._product_integration_hash(
            project_root
        ),
        "product_environment": ge._current_product_environment(),
        "runtime_fingerprint": _qualification_runtime_fingerprint(),
        "reports": primary_reports,
        "selfcheck_reports": selfchecks,
        "subpixel_methods": {
            "parabola": True,
            "gaussian": True,
            "icgn": {"bilinear": True, "bicubic": True, "bspline3": True},
        },
    }
    if candidate:
        payload["candidate_token"] = "a" * 32
    else:
        payload["qualification_session_sha256"] = "f" * 64
    return payload



@pytest.mark.parametrize("damage", ["cpu_bool", "gpu_bool", "ratio_bool", "duration_bool", "speed_nan", "duration_inf", "case_numeric_flag", "case_extra_field", "speed_extra_field", "all_false", "candidate_duration_bool", "candidate_capability_false", "schema_bool", "start_bool"])
def test_numeric_types_and_exact_evidence_remain_fail_closed(damage):
    payload = _record(candidate=damage.startswith("candidate_"))
    if damage in ("cpu_bool", "gpu_bool", "ratio_bool"):
        payload["speed"]["C01"][{"cpu_bool": "cpu_s", "gpu_bool": "gpu_s", "ratio_bool": "ratio"}[damage]] = True
    elif damage == "duration_bool": payload["duration_s"] = True
    elif damage == "speed_nan": payload["speed"]["C01"]["ratio"] = float("nan")
    elif damage == "duration_inf": payload["duration_s"] = float("inf")
    elif damage == "case_numeric_flag": payload["cases"]["C01"]["passed"] = 1
    elif damage == "case_extra_field": payload["cases"]["C01"]["extra"] = 0
    elif damage == "speed_extra_field": payload["speed"]["C01"]["extra"] = 0
    elif damage == "all_false":
        for case in payload["cases"].values(): case["passed"] = False
        payload["capabilities"] = dict.fromkeys(ge.GPU_CAPABILITY_KEYS, False)
    elif damage == "candidate_duration_bool": payload["duration_s"] = False
    elif damage == "candidate_capability_false": payload["capabilities"]["gaussian"] = False
    elif damage == "schema_bool": payload["schema_version"] = True
    else: payload["qualification_started_at_ns"] = True
    with pytest.raises(ValueError):
        ge._validate_qualification_manifest_shape(payload)


@pytest.mark.parametrize("case_id,capability,limit", [
    ("C01", "parabola", 0.10), ("C04", "gaussian", 0.10),
    ("C06", "icgn:bspline3", 0.02),
])
@pytest.mark.parametrize("condition,message", [
    ("ratio", "GPU truth RMSE exceeds 1.02 times the CPU truth RMSE"),
    ("limit", "GPU truth RMSE exceeds the limit"),
    ("repeat", "repeated frames differ between the first and the second pass"),
])
@pytest.mark.parametrize("reported_passed", [False, True])
def test_recorder_recomputes_each_independent_truth_condition(
    monkeypatch, tmp_path, case_id, capability, limit, condition, message,
    reported_passed,
):
    from tests.test_gpu_check_matrix import TOKEN, _record_run

    recorder, destination, paths = _record_run(monkeypatch, tmp_path)
    previous = destination.read_bytes()
    path = paths[case_id]
    payload = json.loads(path.read_text(encoding="utf8"))
    metrics = payload["metrics"]
    if condition == "ratio":
        metrics["truth_rmse_cpu_px"] = 0.001
        metrics["truth_rmse_gpu_px"] = 0.00103
    elif condition == "limit":
        metrics["truth_rmse_cpu_px"] = metrics["truth_rmse_gpu_px"] = limit * 1.1
    else:
        metrics["repeated_frames_equal"] = False
    payload["passed"] = reported_passed
    payload["failures"] = [] if reported_passed else [message]
    path.write_text(json.dumps(payload), encoding="utf8")
    exit_code = recorder.main(["--finalize-token", TOKEN])
    if reported_passed:
        assert exit_code == 1
        assert destination.read_bytes() == previous
    else:
        assert exit_code == 0
        record = json.loads(destination.read_text(encoding="utf8"))
        assert record["cases"][case_id]["passed"] is False
        assert all(value["passed"] is True for key, value in record["cases"].items()
                   if key != case_id)
        # The progressive version of this method also requires its base method.
        assert record["capabilities"] == {
            key: not (key == capability or key.endswith(":" + capability))
            for key in ge.GPU_CAPABILITY_KEYS
        }
