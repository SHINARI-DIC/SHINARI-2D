"""Reasons shown when the GPU is not used, and when IC-GN interpolation is compared.

The comparison of this computer's OpenCV/SciPy interpolation with the GPU
calculation (``src.gpu.sampling_probe``) loads SciPy and the GPU worker
package.  ``plan_gpu_execution`` must run it only when the device setting
allows the GPU, a current check record exists and the settings are otherwise
supported.  The reason texts must name what the user can change.

The subprocess test uses the product Python as a runtime candidate and may
run a capability preflight; it requests no DIC calculation. The check record
is a synthetic file in a temporary folder.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest

import src.i18n as i18n
from src.core import gpu_execution
from src.core.gpu_execution import (
    GPUConfigurationError,
    GPUExecutionPlan,
    GPUPreflightStatus,
    GPURequiredUnavailableError,
    plan_gpu_execution,
)
from src.gpu import sampling_probe
from src.gpu.sampling_probe import SamplingTruth
from src.i18n_catalog import EN
from src.i18n import tr
from tests.test_gpu_execution import _qualification_payload, _qualified_params


REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE = np.zeros((64, 64), dtype=np.uint8)
INTERPOLATIONS = ("bspline3", "bspline5")

INTERPOLATION_REASON = ("setting_icgn_interp", {"interp": "lanczos"})
DETAIL_REASON = ("setting_icgn_values", {})
RECORD_REASON = ("capability_missing", {"capability": "icgn:bspline5"})
SAMPLING_REASON = ("sampling_mismatch", {"interp": "bspline5"})
SUBPIXEL_REASON = ("setting_subpixel", {})
NO_RECORD = gpu_execution.gpu_reason_body("qualification_missing", {})
OUTDATED_RECORD = gpu_execution.gpu_reason_body("qualification_mismatch", {})

MATCHING = SamplingTruth(bspline3=True, bspline5=True, scipy_version="1.17.0", details={})
DIFFERENT = SamplingTruth(bspline3=False, bspline5=False, scipy_version="", details={})


@pytest.fixture(autouse=True)
def _isolated_record(monkeypatch, tmp_path):
    """Point the check record at a temporary file that does not exist yet."""
    monkeypatch.setenv(
        "SHINARI_GPU_QUALIFICATION", str(tmp_path / "qualification.json")
    )
    monkeypatch.delenv("SHINARI_GPU_QUALIFICATION_SELFTEST", raising=False)
    monkeypatch.setattr(i18n, "_LANG", "ja")
    monkeypatch.setattr(gpu_execution, "_runtime_candidates", lambda root: [Path(sys.executable)])
    gpu_execution._PREFLIGHT_CACHE.clear()
    yield
    gpu_execution._PREFLIGHT_CACHE.clear()


def _count_comparisons(monkeypatch, truth=MATCHING) -> list:
    """Replace the comparison with a counter that returns ``truth``."""
    calls: list = []

    def probe():
        calls.append("compared")
        if isinstance(truth, Exception):
            raise truth
        return truth

    monkeypatch.setattr(sampling_probe, "probe_sampling_truth", probe)
    return calls


def _count_runtime_checks(monkeypatch) -> list:
    """Count only the live child probe, retaining static record/sampler checks."""
    calls = []
    def live(runtime, root, **kwargs):
        calls.append("live")
        return GPUPreflightStatus(True, "ready", runtime_python="python.exe")
    monkeypatch.setattr(gpu_execution, "_load_provider_class", lambda: object)
    monkeypatch.setattr(gpu_execution, "_probe_runtime_candidate", live)
    return calls


def _write_record(**changes) -> dict:
    """Write a current check record; ``changes`` replace top-level fields."""
    project_root = gpu_execution._project_root(_qualified_params("auto"))
    payload = _qualification_payload(project_root)
    payload.update(changes)
    Path(os.environ["SHINARI_GPU_QUALIFICATION"]).write_text(
        json.dumps(payload), encoding="utf-8"
    )
    return payload


def _icgn_params(mode="auto", interpolation="bspline5", **kwargs):
    values = {
        "subpixel_method": "icgn",
        "icgn_interp": interpolation,
        "icgn_fallback": "nan",
        "strain_source": "icgn_affine",
    }
    values.update(kwargs)
    return _qualified_params(mode, **values)


def _sentence(reason, ending=None):
    if ending is None:
        return gpu_execution.gpu_reason_text(*reason)
    return tr("{reason} GPU必須のため解析を開始しません。").format(reason=gpu_execution.gpu_reason_body(*reason))


def _display_width(text: str) -> int:
    """Count full-width characters as two columns."""
    return sum(
        2 if unicodedata.east_asian_width(character) in "WFA" else 1
        for character in text
    )


# ---------------------------------------------- when the comparison runs
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_cpu_only_never_compares_interpolation(monkeypatch, interpolation):
    _write_record()
    compared = _count_comparisons(monkeypatch)
    runtime_checks = _count_runtime_checks(monkeypatch)

    plan = plan_gpu_execution(
        _icgn_params("cpu", interpolation), REFERENCE, None, 3
    )

    assert (plan.backend, plan.reason_code) == ("cpu", "cpu_requested")
    assert compared == [] and runtime_checks == []


@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_automatic_without_a_record_never_compares_interpolation(
    monkeypatch, interpolation
):
    compared = _count_comparisons(monkeypatch)

    plan = plan_gpu_execution(
        _icgn_params("auto", interpolation), REFERENCE, None, 3
    )

    assert (plan.backend, plan.reason_code) == ("cpu", "preflight_unavailable")
    assert plan.reason_key == "qualification_missing"
    assert plan.reason == gpu_execution.gpu_reason_text("qualification_missing", {})
    assert compared == []


def test_gpu_required_without_a_record_never_compares_interpolation(monkeypatch):
    compared = _count_comparisons(monkeypatch)

    with pytest.raises(GPURequiredUnavailableError) as captured:
        plan_gpu_execution(_icgn_params("required"), REFERENCE, None, 3)

    assert str(captured.value) == f"{NO_RECORD} GPU必須のため解析を開始しません。"
    assert compared == []


def test_automatic_with_an_outdated_record_never_compares_interpolation(
    monkeypatch,
):
    _write_record(product_integration_hash="0" * 64)
    compared = _count_comparisons(monkeypatch)

    plan = plan_gpu_execution(_icgn_params("auto"), REFERENCE, None, 3)

    assert (plan.backend, plan.reason_code) == ("cpu", "preflight_unavailable")
    assert plan.reason_key == "qualification_mismatch"
    assert plan.reason == gpu_execution.gpu_reason_text("qualification_mismatch", {})
    assert compared == []


@pytest.mark.parametrize("changes, reference_dtype", [
    pytest.param({"icgn_interp": "lanczos"}, np.uint8, id="lanczos"),
    pytest.param({"icgn_fallback": "invalid"}, np.uint8, id="fallback_invalid"),
    pytest.param({"icgn_max_iter": 0}, np.uint8, id="zero_iterations"),
    pytest.param({"method": "muDIC"}, np.uint8, id="mudic"),
])
def test_automatic_with_a_record_but_unsupported_settings_never_compares(
    monkeypatch, changes, reference_dtype
):
    _write_record()
    compared = _count_comparisons(monkeypatch)
    runtime_checks = _count_runtime_checks(monkeypatch)
    params = _icgn_params("auto")
    for name, value in changes.items():
        setattr(params, name, value)

    plan = plan_gpu_execution(
        params, np.zeros((64, 64), dtype=reference_dtype), None, 3
    )

    assert (plan.backend, plan.reason_code) == (
        "cpu", "unsupported_configuration",
    )
    assert plan.reason == gpu_execution.gpu_reason_text(plan.reason_key, plan.reason_detail)
    assert plan.reason_key.startswith("setting_")
    assert compared == [] and runtime_checks == []


@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("mode", ["auto", "required"])
def test_a_record_and_supported_settings_compare_once(
    monkeypatch, interpolation, mode
):
    _write_record()
    compared = _count_comparisons(monkeypatch)
    runtime_checks = _count_runtime_checks(monkeypatch)
    params = _icgn_params(mode, interpolation)

    plan = plan_gpu_execution(params, REFERENCE, None, 3)

    assert (plan.backend, plan.reason_code) == ("gpu", "gpu_preflight_ready")
    assert compared == ["compared"]
    assert runtime_checks == ["live"]


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_other_interpolation_methods_never_compare(monkeypatch, method):
    _write_record()
    compared = _count_comparisons(monkeypatch, DIFFERENT)
    _count_runtime_checks(monkeypatch)

    plan = plan_gpu_execution(
        _qualified_params("auto", subpixel_method=method), REFERENCE, None, 3
    )

    assert (plan.backend, plan.reason_code) == ("gpu", "gpu_preflight_ready")
    assert compared == []


def test_small_automatic_workload_is_decided_before_the_comparison(monkeypatch):
    _write_record()
    compared = _count_comparisons(monkeypatch)
    runtime_checks = _count_runtime_checks(monkeypatch)
    params = _icgn_params("auto")
    params.extra["gpu_execution"]["auto_min_point_frames"] = 10 ** 9
    for truth in (MATCHING, DIFFERENT):
        monkeypatch.setattr(sampling_probe, "probe_sampling_truth", lambda: compared.append("compared") or truth)
        plan = plan_gpu_execution(params, REFERENCE, None, 3)
        assert (plan.backend, plan.reason_code) == ("cpu", "auto_small_workload")
        assert plan.reason_key == "small_workload"
        assert compared == [] and runtime_checks == []


# ------------------------------------- reasons that depend on this computer
def test_record_without_the_interpolation_is_named_without_comparing(
    monkeypatch,
):
    payload = _write_record()
    payload["cases"]["C17"]["passed"] = False
    payload["capabilities"]["icgn:bspline5"] = False
    payload["capabilities"]["progressive:icgn:bspline5"] = False
    payload["capabilities"].update({key: False for key in gpu_execution._GPU_STATEFUL_KEYS if key.endswith("icgn:bspline5")})
    payload["capabilities"].update({key: False for key in gpu_execution._GPU_PROGRESSIVE_CARRYOVER_KEYS if key.endswith("icgn:bspline5")})
    payload["capabilities"].update({key: False for key in gpu_execution._GPU_QUADRATIC_KEYS if key.endswith("icgn:bspline5")})
    _write_record(cases=payload["cases"], capabilities=payload["capabilities"])
    compared = _count_comparisons(monkeypatch)
    runtime_checks = _count_runtime_checks(monkeypatch)

    plan = plan_gpu_execution(_icgn_params("auto"), REFERENCE, None, 3)
    assert (plan.backend, plan.reason_code) == (
        "cpu", "preflight_unavailable",
    )
    assert plan.reason == _sentence(RECORD_REASON)
    assert plan.reason_key == "capability_missing"
    with pytest.raises(GPURequiredUnavailableError) as captured:
        plan_gpu_execution(_icgn_params("required"), REFERENCE, None, 3)
    assert str(captured.value) == _sentence(
        RECORD_REASON, "GPU必須のため解析を開始しません。"
    )
    assert compared == [] and runtime_checks == []

    # The other interpolations of the same record are still used.
    other = plan_gpu_execution(
        _icgn_params("auto", "bspline3"), REFERENCE, None, 3
    )
    assert other.backend == "gpu" and compared == ["compared"]


@pytest.mark.parametrize("truth", [
    pytest.param(DIFFERENT, id="different_result"),
    pytest.param(RuntimeError("probe broke"), id="comparison_failed"),
])
def test_different_interpolation_with_a_current_record_keeps_the_cpu(
    monkeypatch, truth
):
    _write_record()
    compared = _count_comparisons(monkeypatch, truth)
    runtime_checks = _count_runtime_checks(monkeypatch)

    plan = plan_gpu_execution(_icgn_params("auto"), REFERENCE, None, 3)
    assert (plan.backend, plan.reason_code) == (
        "cpu", "preflight_unavailable",
    )
    assert plan.reason == _sentence(SAMPLING_REASON)
    assert plan.reason_key == "sampling_mismatch"
    with pytest.raises(GPURequiredUnavailableError) as captured:
        plan_gpu_execution(_icgn_params("required"), REFERENCE, None, 3)
    assert str(captured.value) == _sentence(
        SAMPLING_REASON, "GPU必須のため解析を開始しません。"
    )
    assert compared == ["compared", "compared"] and runtime_checks == []


def test_each_interpolation_is_compared_separately(monkeypatch):
    _write_record()
    _count_comparisons(
        monkeypatch, SamplingTruth(bspline3=True, bspline5=False, scipy_version="1.17.0", details={})
    )
    _count_runtime_checks(monkeypatch)

    backends = {
        name: plan_gpu_execution(
            _icgn_params("auto", name), REFERENCE, None, 3
        ).backend
        for name in INTERPOLATIONS
    }

    assert backends == {"bspline3": "gpu", "bspline5": "cpu"}


# ----------------------------------------------- the two reason functions
def test_setting_reasons_never_compare_and_all_reasons_compare_last(
    monkeypatch,
):
    compared = _count_comparisons(monkeypatch, DIFFERENT)
    supported = _icgn_params("required")

    assert gpu_execution._unsupported_setting_reasons(
        supported, REFERENCE, 3
    ) == []
    assert compared == []
    assert gpu_execution._unsupported_reasons(supported, REFERENCE, 3) == [
        SAMPLING_REASON
    ]
    assert compared == ["compared"]

    unsupported = _icgn_params("required")
    unsupported.icgn_interp = "lanczos"
    reasons = gpu_execution._unsupported_reasons(unsupported, REFERENCE, 3)
    assert reasons == gpu_execution._unsupported_setting_reasons(
        unsupported, REFERENCE, 3
    )
    assert len(reasons) == 1 and SAMPLING_REASON not in reasons
    assert compared == ["compared"]


def test_a_resolved_gpu_plan_is_still_rechecked_against_the_comparison(
    monkeypatch,
):
    params = _icgn_params("required")
    plan = GPUExecutionPlan(
        requested_mode="required",
        backend="gpu",
        reason="ready",
        reason_code="gpu_preflight_ready",
        frame_count=3,
        fused_threads=512,
        runtime_python="python.exe",
    )
    _count_comparisons(monkeypatch, MATCHING)
    assert gpu_execution._validate_prevalidated_plan(
        plan, params, REFERENCE, None, 3
    ) is plan
    _count_comparisons(monkeypatch, DIFFERENT)
    with pytest.raises(GPUConfigurationError):
        gpu_execution._validate_prevalidated_plan(
            plan, params, REFERENCE, None, 3
        )


# -------------------------- comparison imports need a runtime and a record
_PLAN_SCRIPT = """
import json, sys
import numpy as np
from src.core import gpu_execution
from src.core.dic_engine import DICParameters

params = DICParameters(
    method="TplMatch", subset_size=21, step_size=20, search_range=12,
    subpixel_method="icgn", icgn_interp="bspline5", icgn_fallback="nan",
    update_reference=False,
    extra={"gpu_execution": {
        "schema_version": 1, "mode": "auto", "numerical_mode": "fast",
        "fused_threads": 512, "auto_min_point_frames": 0,
    }},
)
plan = gpu_execution.plan_gpu_execution(
    params, np.zeros((64, 64), dtype=np.uint8), None, 3
)
loaded = sorted(
    name for name in sys.modules
    if name in ("scipy.ndimage", "src.gpu.sampling_probe")
    or name.startswith("src.gpu_worker")
)
print(json.dumps({"code": plan.reason_code, "backend": plan.backend, "loaded": loaded}))
"""


@pytest.mark.parametrize("with_record", [False, True])
@pytest.mark.parametrize("with_runtime", [False, True])
def test_planning_loads_the_comparison_only_with_a_current_record(
    tmp_path, with_record, with_runtime
):
    """A fresh process shows which modules one IC-GN plan loads."""
    if with_record:
        _write_record()
    environment = dict(os.environ)
    environment.update({
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        # The product Python stands in for an available runtime candidate.
        # With a current record, planning may run its capability preflight.
        "LOCALAPPDATA": str(tmp_path / "local_app_data"),
        "SHINARI_GPU_RUNTIME": (
            str(Path(sys.executable).parents[1]) if with_runtime
            else str(tmp_path / "no_gpu_runtime")
        ),
    })

    completed = subprocess.run(
        [sys.executable, "-B", "-c", _PLAN_SCRIPT],
        cwd=str(REPO_ROOT),
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert result["backend"] == "cpu"
    assert result["code"] == "preflight_unavailable"
    if with_record and with_runtime:
        assert "src.gpu.sampling_probe" in result["loaded"]
        assert "scipy.ndimage" in result["loaded"]
        assert any(
            name.startswith("src.gpu_worker") for name in result["loaded"]
        )
    else:
        assert result["loaded"] == []


# ------------------------------------------------------------ the wording
_SETTING_CASES = (
    ({"icgn_interp": "lanczos"}, [INTERPOLATION_REASON]),
    ({"icgn_fallback": "parabola"}, []),
    ({"icgn_max_iter": 30}, []),
    ({"icgn_max_iter": True}, [DETAIL_REASON]),
    ({"icgn_max_iter": 20.0}, [DETAIL_REASON]),
    ({"icgn_conv_tol": 1.0e-3}, []),
    ({"icgn_reject_zncc": 0.6}, []),
    ({"icgn_seed_retry": "yes"}, [DETAIL_REASON]),
    ({"icgn_seed_retry_max_dev": float("nan")}, [DETAIL_REASON]),
    ({"icgn_seed_retry_max_dev": -1.0}, [DETAIL_REASON]),
    ({"icgn_interp": "lanczos", "icgn_max_iter": 1001}, [INTERPOLATION_REASON, DETAIL_REASON]),
    ({"subpixel_method": "parabola"}, []),
    ({"subpixel_method": "gaussian"}, []),
    ({"subpixel_method": "quintic"}, [SUBPIXEL_REASON]),
    ({"icgn_seed_retry": False}, []),
    ({"icgn_seed_retry_max_dev": 0.0}, []),
    ({"strain_source": "grid"}, []),
    ({"icgn_interp": "bspline5"}, []),
    ({"icgn_interp": "bspline3"}, []),
)


@pytest.mark.parametrize("changes, expected", [
    pytest.param(
        changes, expected,
        id=",".join(f"{name}={value!r}" for name, value in changes.items()),
    )
    for changes, expected in _SETTING_CASES
])
def test_each_unsupported_icgn_setting_names_what_to_change(changes, expected):
    params = _icgn_params("required")
    for name, value in changes.items():
        setattr(params, name, value)

    assert gpu_execution._unsupported_setting_reasons(
        params, REFERENCE, 3
    ) == expected


def test_grid_strain_with_parabola_or_gaussian_is_supported():
    for method in ("parabola", "gaussian"):
        params = _qualified_params("required", subpixel_method=method)
        assert gpu_execution._unsupported_setting_reasons(
            params, REFERENCE, 3
        ) == []


def test_reason_sentence_in_japanese_and_english(monkeypatch):
    params = _icgn_params("auto")
    params.icgn_interp = "lanczos"
    japanese = plan_gpu_execution(params, REFERENCE, None, 3)
    assert japanese.reason_key == "setting_icgn_interp"
    assert japanese.reason == _sentence(INTERPOLATION_REASON)
    monkeypatch.setattr(i18n, "_LANG", "en")
    english = plan_gpu_execution(params, REFERENCE, None, 3)
    assert english.reason_key == japanese.reason_key
    assert english.reason == "Running on the CPU: The IC-GN interpolation “lanczos” is not supported on the GPU."


@pytest.mark.parametrize("source", [
    "［段階的解析］はGPUの対象外です。",
    "IC-GNの棄却点を放物線で補う設定はGPUの対象外です。",
])
def test_unused_blanket_gpu_exclusions_are_absent_from_catalog(source):
    assert source not in EN


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("key, japanese, english", [
    (
        "setting_update_reference",
        "［逐次参照更新］はGPUの対象外です。",
        "“Incremental correlation” is not supported on the GPU.",
    ),
    (
        "setting_global_motion",
        "［大域動き補償］はGPUの対象外です。",
        "“Global motion prediction” is not supported on the GPU.",
    ),
    (
        "setting_adaptive_reference",
        "［適応参照更新］はGPUの対象外です。",
        "“Adaptive reference update” is not supported on the GPU.",
    ),
])
def test_historical_reference_and_gmc_reasons_keep_their_formatter(
    monkeypatch, language, key, japanese, english,
):
    monkeypatch.setattr(i18n, "_LANG", language)
    expected = japanese if language == "ja" else english
    prefix = "CPUで解析: " if language == "ja" else "Running on the CPU: "

    assert EN[japanese] == english
    assert gpu_execution.gpu_reason_body(key, {}) == expected
    assert gpu_execution.gpu_reason_text(key, {}) == prefix + expected
    assert gpu_execution.gpu_reason_kind(key) == "caution"


@pytest.mark.parametrize("mode", ["auto", "required"])
@pytest.mark.parametrize("changes,capability,failed_case", [
    pytest.param(
        {"global_motion_comp": True}, "fixed:gmc:icgn:bspline5", "X08",
        id="global-motion",
    ),
    pytest.param(
        {"adaptive_reference": True}, "adaptive:icgn:bspline5", "X12",
        id="adaptive-reference",
    ),
    pytest.param(
        {"icgn_fallback": "parabola"}, "icgn:bspline5", "E-fallback",
        id="parabolic-rejection-handling",
    ),
    pytest.param(
        {"icgn_fallback": "parabola", "icgn_shape": "quadratic"}, "quadratic:icgn:bspline5",
        "E-fallback-quadratic", id="quadratic-parabolic-rejection-handling",
    ),
])
def test_newly_supported_settings_check_capability_before_sampling_and_runtime(
    monkeypatch, mode, changes, capability, failed_case,
):
    params = _icgn_params(mode, **changes)
    assert gpu_execution.gpu_capability_key(params) == capability
    complete = _write_record()
    partial = json.loads(json.dumps(complete))
    # Keep every field, case, and capability. Derive the partial capability set
    # from one failed piece of evidence, rather than damaging the record shape.
    partial["cases"][failed_case]["passed"] = False
    partial["capabilities"] = gpu_execution._qualification_expected_capabilities(
        partial["cases"])
    unavailable = {key for key, passed in partial["capabilities"].items()
                   if not passed}
    if failed_case == "E-fallback":
        # The record has no fallback-only key: this evidence gates every IC-GN
        # capability, including ordinary fixed-reference IC-GN.
        assert unavailable == {key for key in gpu_execution.GPU_CAPABILITY_KEYS
                               if "icgn:" in key}
        assert partial["capabilities"]["parabola"] is True
    elif failed_case == "E-fallback-quadratic":
        # Only the quadratic keys need the quadratic fallback evidence.
        assert unavailable == set(gpu_execution._GPU_QUADRATIC_KEYS)
        assert partial["capabilities"]["icgn:bspline5"] is True
    else:
        # The quadratic key of the same route also needs this affine key.
        assert unavailable == {capability, capability.replace("icgn:", "quadratic:icgn:")}
        assert partial["capabilities"]["icgn:bspline5"] is True
    assert gpu_execution._validate_qualification_manifest_shape(partial) == "final"
    assert not gpu_execution._qualification_covers(partial, params)
    _write_record(cases=partial["cases"], capabilities=partial["capabilities"])
    compared = _count_comparisons(monkeypatch)
    runtime_checks = _count_runtime_checks(monkeypatch)

    if mode == "auto":
        rejected = plan_gpu_execution(params, REFERENCE, None, 3)
        assert (rejected.backend, rejected.reason_code) == (
            "cpu", "preflight_unavailable")
        assert rejected.reason_key == "capability_missing"
        assert rejected.reason_detail == {"capability": capability}
    else:
        with pytest.raises(GPURequiredUnavailableError) as captured:
            plan_gpu_execution(params, REFERENCE, None, 3)
        meta = captured.value.execution_meta
        assert meta["plan_reason_key"] == "capability_missing"
        assert meta["plan_reason_detail"] == {"capability": capability}
    assert compared == [] and runtime_checks == []

    # The identical settings become usable with complete evidence. An always-
    # rejecting stub cannot satisfy both halves of this test.
    assert gpu_execution._validate_qualification_manifest_shape(complete) == "final"
    assert gpu_execution._qualification_covers(complete, params)
    _write_record(cases=complete["cases"], capabilities=complete["capabilities"])
    accepted = plan_gpu_execution(params, REFERENCE, None, 3)
    assert (accepted.backend, accepted.reason_code) == ("gpu", "gpu_preflight_ready")
    assert compared == ["compared"]
    assert runtime_checks == ["live"]
