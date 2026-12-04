"""GPU reason keys, text and transition contracts (no CUDA required)."""
import ast
import json
from pathlib import Path
import re
import string
import subprocess
import sys
import unicodedata
import numpy as np
import pytest
from src.core import gpu_execution as ge
from src.core.dic_engine import DICParameters
from src.gpu.worker_client import GPUWorkerExecutionError
from src.i18n import tr
from src.i18n_catalog import EN
from tests.test_gpu_execution import _qualification_payload, _FakeSequenceEngine


@pytest.fixture(autouse=True)
def _isolated(monkeypatch,tmp_path):
    import src.i18n as i18n
    monkeypatch.setattr(i18n,"_LANG","ja")
    monkeypatch.setenv("SHINARI_GPU_QUALIFICATION",str(tmp_path/"qualification.json"))
    monkeypatch.delenv("SHINARI_GPU_QUALIFICATION_SELFTEST",raising=False)
    monkeypatch.setattr(ge,"_runtime_candidates",lambda root:[Path(sys.executable)])
    ge._PREFLIGHT_CACHE.clear()
    yield
    ge._PREFLIGHT_CACHE.clear()


def _params(mode="auto",**changes):
    values=dict(method="TplMatch",subset_size=21,step_size=10,search_range=12,subpixel_method="parabola")
    values.update(changes)
    p=DICParameters(**values)
    p.extra["gpu_execution"]=dict(schema_version=1,mode=mode,numerical_mode="fast",fused_threads=512)
    return p


def _plan(p=None,**kwargs):
    return ge.plan_gpu_execution(p or _params(),np.zeros((1024,1024),np.uint8),None,500,**kwargs)


def _fail(*args,**kwargs):
    pytest.fail("unexpected live GPU probe")


def _good_record(monkeypatch):
    p=_params(subpixel_method="icgn",icgn_interp="bspline5")
    payload=_qualification_payload(ge._project_root(p))
    ge._qualification_manifest_path().write_text(json.dumps(payload),encoding="utf-8")
    monkeypatch.setattr(ge,"_load_provider_class",lambda:object)
    monkeypatch.setattr(ge,"_icgn_sampling_matches",lambda interp:True)
    monkeypatch.setattr(ge,"_runtime_probe_cache_key",lambda *a:("reason-tests",))
    monkeypatch.setattr(ge,"_collect_runtime_probe_payload",lambda *a,**k:{"runtime_fingerprint":payload["runtime_fingerprint"]})
    return p


def test_large_geometry_proceeds_to_qualification(monkeypatch):
    _good_record(monkeypatch)
    assert _plan(_params(search_range=64)).backend == "gpu"


def test_large_subset_proceeds_to_qualification(monkeypatch):
    _good_record(monkeypatch)
    assert _plan(_params(subset_size=107,search_range=1)).backend == "gpu"


def test_required_mode_uses_the_body_without_the_prefix():
    with pytest.raises(ge.GPURequiredUnavailableError) as e:
        _plan(_params("required",update_reference=True))
    assert str(e.value)=="選択した補間方法はGPUの対象外です。 GPU必須のため解析を開始しません。"
    assert e.value.execution_meta["plan_reason_key"]=="setting_subpixel"


def test_first_setting_reason_is_shown_and_all_are_recorded():
    p=_plan(_params(update_reference=True,search_range=64))
    assert p.reason_key=="setting_subpixel"
    assert p.reason_detail["all_keys"]==["setting_subpixel"]


def test_small_workload_comes_before_the_runtime_check(monkeypatch):
    monkeypatch.setattr(ge,"probe_gpu_runtime",_fail)
    p=ge.plan_gpu_execution(_params(),np.zeros((64,64),np.uint8),None,3)
    assert p.reason_key=="small_workload" and p.reason_code=="auto_small_workload"


def test_missing_runtime_comes_before_the_setting_reasons(monkeypatch,tmp_path):
    monkeypatch.setattr(ge,"_runtime_candidates",lambda root:[tmp_path/"none/python.exe"])
    monkeypatch.setattr(ge,"probe_gpu_runtime",_fail)
    for params in (_params(update_reference=True,search_range=64),_params()):
        p=_plan(params)
        assert p.backend=="cpu" and p.reason_key=="gpu_runtime_missing"
        assert p.reason_code=="preflight_unavailable" and p.reason_detail=={}
        assert p.reason==ge.gpu_reason_text("gpu_runtime_missing",{})
        assert ge.gpu_reason_kind(p.reason_key)=="info"
    with pytest.raises(ge.GPURequiredUnavailableError) as e:
        _plan(_params("required",update_reference=True,search_range=64))
    assert e.value.execution_meta["plan_reason_key"]=="setting_subpixel"


@pytest.mark.parametrize("stage,key",[(1,"gpu_runtime_missing"),(2,"gpu_program_incomplete"),(3,"qualification_missing"),(4,"capability_missing"),(5,"gpu_program_incomplete"),(6,"sampling_mismatch"),(7,"gpu_probe_timeout")])
def test_probe_order(monkeypatch,tmp_path,stage,key):
    p=_good_record(monkeypatch)
    if stage==1:
        monkeypatch.setattr(ge,"_runtime_candidates",lambda root:[tmp_path/"missing"])
    elif stage==2: monkeypatch.setattr(ge,"_LOADED_PRODUCT_INTEGRATION_HASH",None)
    elif stage==3: monkeypatch.setenv("SHINARI_GPU_QUALIFICATION",str(tmp_path/"missing.json"))
    elif stage==4: monkeypatch.setattr(ge,"_qualification_covers",lambda *a:False)
    elif stage==5: monkeypatch.setattr(ge,"_load_provider_class",lambda:(_ for _ in ()).throw(RuntimeError("load")))
    elif stage==6: monkeypatch.setattr(ge,"_icgn_sampling_matches",lambda *a:False)
    else: monkeypatch.setattr(ge,"_collect_runtime_probe_payload",lambda *a,**k:(_ for _ in ()).throw(subprocess.TimeoutExpired("probe",20)))
    assert ge.probe_gpu_runtime(p).reason_key==key


def test_probe_without_capability_check(monkeypatch):
    p=_good_record(monkeypatch)
    monkeypatch.setattr(ge,"_qualification_covers",lambda *a:False)
    monkeypatch.setattr(ge,"_icgn_sampling_matches",_fail)
    assert ge.probe_gpu_runtime(p,require_capability=False).available is True


def test_prevalidated_plan_still_checks_the_record(monkeypatch):
    p=_good_record(monkeypatch)
    monkeypatch.setattr(ge,"_qualification_covers",lambda *a:False)
    monkeypatch.setattr(ge,"_collect_runtime_probe_payload",_fail)
    ready=ge.GPUExecutionPlan("auto","gpu","ready",reason_code="gpu_preflight_ready",frame_count=500,fused_threads=512,runtime_python=sys.executable)
    assert _plan(p,prevalidated_gpu_plan=ready).reason_key=="capability_missing"


def _sequence(monkeypatch,key=None,mode="auto",short=False,backend="gpu",injected_error=None):
    p=_params(mode, subpixel_method="icgn", icgn_interp="bspline5")
    plan=ge.GPUExecutionPlan(mode,"gpu","ready",reason_code="gpu_preflight_ready",frame_count=6,fused_threads=512,runtime_python=sys.executable)
    if backend == "cpu":
        plan=ge.GPUExecutionPlan(mode,"cpu",ge.gpu_reason_text("small_workload",{}),reason_code="auto_small_workload",reason_key="small_workload",frame_count=6,fused_threads=512)
    monkeypatch.setattr(ge,"plan_gpu_execution",lambda *a,**k:plan)
    fail_at=2 if key=="low_texture_frame" or mode=="required" else 4 if key=="gpu_failed_midrun" else 0
    if key in ("gpu_busy","gpu_runtime_mismatch"):
        error=type("GPUDeviceBusyError" if key=="gpu_busy" else "GPUWorkerRuntimeMismatchError",(RuntimeError,),{})("x")
    elif key in ("low_texture_frame","gpu_capacity","gpu_memory"):
        error=GPUWorkerExecutionError("x",**({"worker_error_type":"ZNCCCapacityError"} if key=="gpu_capacity" else {"worker_error_code":"out_of_memory" if key=="gpu_memory" else key}))
    else:error=RuntimeError("x")
    if injected_error is not None:error=injected_error
    class GPU(_FakeSequenceEngine):
        def process_frame(self,frame):
            if key is not None and self.process_calls==fail_at:raise error
            return super().process_frame(frame)
    cpu=[]
    def cpu_factory(*a,**k):
        assert not short, "sequence data error must not create a CPU engine"
        engine=_FakeSequenceEngine("cpu");cpu.append(engine);return engine
    outcome=ge.execute_frame_sequence(p,np.zeros((64,64),np.uint8),None,lambda:iter(range(4 if short else 6)),6,engine_factory=cpu_factory,gpu_engine_factory=lambda *a,**k:GPU("gpu"),allow_short_sequence=False)
    return outcome,cpu


@pytest.mark.parametrize("key,error_case", [
    (key, None) for key in ("gpu_busy", "gpu_runtime_mismatch", "low_texture_frame",
                            "gpu_capacity", "gpu_memory", "gpu_start_failed", "gpu_failed_midrun")
] + [("qualification_mismatch", "required_plan"), ("gpu_memory", "memory_text")])
def test_fallback_keys(monkeypatch,key,error_case):
    injected_error = None
    if error_case == "required_plan":
        injected_error = ge.GPURequiredUnavailableError("x", execution_meta={
            "plan_reason_key": key, "plan_reason_detail": {"origin": "preserved"},
        })
    elif error_case == "memory_text":
        injected_error = RuntimeError("device allocation failed: OutOfMemoryError")
    result,cpu=_sequence(monkeypatch,key,injected_error=injected_error)
    m=result.execution_meta
    assert m["fallback_reason_key"]==key and m["cpu_fallback"] is True and m["actual_backend"]=="cpu"
    assert result.results==[f"cpu:{i}" for i in range(6)]
    assert len(cpu)==1
    if key=="low_texture_frame":
        assert m["discarded_gpu_frames"]==2 and "3枚目" in m["fallback_reason"]
    if key=="gpu_failed_midrun":assert m["fallback_reason_detail"]=={"frame":5}
    if error_case == "required_plan":assert m["fallback_reason_detail"] == {"origin": "preserved"}


def test_required_mode_failure_text_preserves_cause(monkeypatch):
    with pytest.raises(ge.GPUExecutionError) as e:_sequence(monkeypatch,"gpu_failed_midrun",mode="required")
    assert str(e.value)=="GPU必須のため停止: GPUの計算が3枚目で失敗しました。\n続く場合はログを添えて報告してください。"


def test_sequence_data_error_does_not_fall_back(monkeypatch):
    # The forbidden CPU constructor makes a retry fail this test immediately.
    with pytest.raises(ge.GPUSequenceDataError):_sequence(monkeypatch,short=True)


def test_meta_has_the_new_fields(monkeypatch):
    for backend in ("cpu", "gpu"):
        outcome,cpu=_sequence(monkeypatch,backend=backend)
        meta=outcome.execution_meta
        assert {"plan_reason_key","plan_reason_detail","fallback_reason_key","fallback_reason_detail","capability_key"}<=meta.keys()
        assert meta["capability_key"]=="icgn:bspline5"
        assert meta["actual_backend"]==backend
        assert meta["fallback_reason_key"]=="" and meta["fallback_reason_detail"]=={}
        assert meta["plan_reason_key"]==("small_workload" if backend=="cpu" else "")
        assert len(cpu)==(1 if backend=="cpu" else 0)


REASON_KINDS = {'cpu_requested': 'info', 'setting_method': 'caution', 'setting_update_reference': 'caution', 'setting_global_motion': 'caution', 'setting_adaptive_reference': 'caution', 'setting_progressive': 'caution', 'setting_progressive_carryover': 'caution', 'setting_subpixel': 'caution', 'setting_icgn_interp': 'caution', 'setting_icgn_fallback': 'caution', 'setting_icgn_values': 'caution', 'setting_numerical_mode': 'caution', 'input_dtype': 'caution', 'input_shape': 'caution', 'geometry': 'caution', 'no_frames': 'caution', 'small_workload': 'info', 'gpu_runtime_missing': 'info', 'gpu_program_incomplete': 'caution', 'qualification_missing': 'caution', 'product_updated_restart': 'caution', 'qualification_mismatch': 'caution', 'capability_missing': 'caution', 'sampling_mismatch': 'caution', 'gpu_probe_timeout': 'caution', 'gpu_probe_failed': 'caution', 'gpu_environment_changed': 'caution', 'gpu_busy': 'caution', 'gpu_runtime_mismatch': 'failure', 'low_texture_frame': 'caution', 'constant_template_roundoff': 'caution', 'gpu_capacity': 'caution', 'gpu_memory': 'caution', 'gpu_start_failed': 'failure', 'gpu_failed_midrun': 'failure', 'batch_gpu_failure': 'caution'}


def test_every_key_has_kind_body_and_english():
    formatter = string.Formatter()
    details = {"method": "muDIC", "interp": "bspline5", "dtype": "float64",
               "subset_size": 105, "search_range": 500, "max_search_range": 1,
               "frame": 99999, "capability": "icgn:bspline5"}
    tree = ast.parse((Path(__file__).resolve().parents[1] / "src/core/gpu_execution.py").read_text(encoding="utf-8"))
    literals = [n.args[0].value for n in ast.walk(tree)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == "tr" and n.args and isinstance(n.args[0], ast.Constant)
                and isinstance(n.args[0].value, str)]
    for key, kind in REASON_KINDS.items():
        assert ge.gpu_reason_kind(key) == kind
        text = ge.gpu_reason_text(key, details)
        assert text and text.count("\n") <= 1
        assert all(sum(2 if unicodedata.east_asian_width(c) in "WFA" else 1 for c in line) <= 80 for line in text.splitlines())
        body = ge.gpu_reason_body(key, details)
        matches = []
        values = dict(details, S=105, R=500, Rmax=1)
        values["capability"] = ge.gpu_capability_label(details["capability"])
        for literal in literals:
            try:
                if literal.format(**values) == body:
                    matches.append(literal)
            except (KeyError, ValueError):
                pass
        assert len(matches) == 1
        literal = matches[0]
        assert literal in EN
        internal_terms = ("provider", "worker", "schema", "gate", "fallback", "contract", "opencv", "scipy", "sampling")
        assert not any(term in literal.lower() for term in internal_terms), key
        assert not any(term in EN[literal].lower() for term in internal_terms), key
        fields = lambda value: {name for _, name, _, _ in formatter.parse(value) if name is not None}
        assert fields(literal) == fields(EN[literal])
    assert len(REASON_KINDS) == 36
    assert ge.gpu_reason_kind("") == ge.gpu_reason_kind("unknown") == ""


@pytest.mark.parametrize("discarded", [0, 38])
@pytest.mark.parametrize("wrapped", [False, True])
def test_constant_subset_roundoff_is_a_data_caution(discarded, wrapped):
    error = GPUWorkerExecutionError(
        "private worker diagnostic", worker_error_code="constant_template_roundoff")
    if wrapped:
        outer = RuntimeError("private wrapper diagnostic")
        outer.__cause__ = error
        error = outer
    key, detail = ge._fallback_reason(error, discarded)
    assert key == "constant_template_roundoff"
    assert detail == {"frame": discarded + 1}
    assert ge.gpu_reason_kind(key) == "caution"


@pytest.mark.parametrize("lang,body", [
    ("ja", "3枚目に模様のない比較領域がありました。\n解析範囲または参照画像を見直してください。"),
    ("en", "Frame 3 contains a subset with no texture.\nReview the ROI or reference image."),
])
def test_constant_subset_reason_has_cause_and_action(monkeypatch, lang, body):
    import src.i18n as i18n
    monkeypatch.setattr(i18n, "_LANG", lang)
    assert ge.gpu_reason_body("constant_template_roundoff", {"frame": 3}) == body
    assert ge.gpu_reason_text("constant_template_roundoff", {"frame": 3}) == (
        tr("GPUの結果を破棄してCPUで解析: {reason}").format(reason=body))


_JAPANESE = re.compile(r"[ぁ-んァ-ヶ一-龥]")
_COMBINED_LABEL_PARTS = {
    "ja": ("段階的解析", "逐次初期値更新", "二次形状関数", "放物線", "ガウス"),
    "en": ("Progressive analysis", "Incremental initial guess",
           "Second-order shape function", "Parabolic fit", "Gaussian fit"),
    "fr": ("Analyse progressive", "Estimation initiale incrémentale",
           "Fonction de forme d’ordre 2", "Ajustement parabolique", "Ajustement gaussien"),
}


@pytest.mark.parametrize("lang", ["ja", "en", "fr"])
def test_progressive_carryover_reason_names_the_combination(monkeypatch, lang):
    # Since 1.25.0 progressive reduction with the incremental initial guess
    # has its own GPU check. Without a pass, Auto runs on the CPU and GPU
    # required does not start, both with a reason naming the combination;
    # every part of that name reads in the active language.
    import src.i18n as i18n
    monkeypatch.setattr(i18n, "_LANG", lang)
    progressive, carryover, quadratic, parabola, gaussian = _COMBINED_LABEL_PARTS[lang]
    expected = {
        "progressive:carryover:parabola": (progressive, carryover, parabola),
        "progressive:carryover:gaussian": (progressive, carryover, gaussian),
        "progressive:carryover:icgn:bspline3": (progressive, carryover, "IC-GN bspline3"),
        "progressive:carryover:icgn:bspline5": (progressive, carryover, "IC-GN bspline5"),
        "progressive:carryover:quadratic:icgn:bspline3":
            (progressive, carryover, quadratic, "IC-GN bspline3"),
        "progressive:carryover:quadratic:icgn:bspline5":
            (progressive, carryover, quadratic, "IC-GN bspline5"),
    }
    assert set(expected) <= set(ge.GPU_CAPABILITY_KEYS)
    for capability, parts in expected.items():
        label = ge.gpu_capability_label(capability)
        assert label == " / ".join(parts)
        detail = {"capability": capability}
        body = ge.gpu_reason_body("capability_missing", detail)
        assert label in body and body.count("\n") == 1
        auto = ge.gpu_reason_text("capability_missing", detail)
        required = tr("{reason} GPU必須のため解析を開始しません。").format(reason=body)
        for text in (auto, required):
            assert label in text
            assert lang == "ja" or not _JAPANESE.search(text), text
    assert ge.gpu_reason_text(
        "capability_missing", {"capability": "progressive:carryover:icgn:bspline5"}
    ) == {
        "ja": "CPUで解析: このPCのGPU確認で次が不合格です: "
              "段階的解析 / 逐次初期値更新 / IC-GN bspline5\n"
              "setup.bat の表示で結果を確かめてください。",
        "en": "Running on the CPU: The GPU check on this PC failed for: "
              "Progressive analysis / Incremental initial guess / IC-GN bspline5\n"
              "See the result that setup.bat prints.",
        "fr": "Analyse sur le CPU : Échec de la vérification du GPU sur ce PC pour : "
              "Analyse progressive / Estimation initiale incrémentale / IC-GN bspline5\n"
              "Consultez le résultat affiché par setup.bat.",
    }[lang]


def _constant_subset_sequence(monkeypatch, fail_at, mode):
    params = _params(mode, subpixel_method="icgn", icgn_interp="bspline5")
    plan = ge.GPUExecutionPlan(mode, "gpu", "ready", frame_count=4,
                               fused_threads=512, runtime_python=sys.executable)
    monkeypatch.setattr(ge, "plan_gpu_execution", lambda *a, **k: plan)
    frames_read, cpu_engines = [], []

    class GPU(_FakeSequenceEngine):
        def process_frame(self, frame):
            if self.process_calls == fail_at:
                raise GPUWorkerExecutionError(
                    "private worker diagnostic", worker_error_code="constant_template_roundoff")
            return super().process_frame(frame)

    gpu = GPU("gpu")

    def frames():
        attempt = []
        frames_read.append(attempt)
        for index in range(4):
            attempt.append(index)
            yield index

    def cpu_factory(*a, **k):
        assert mode == "auto", "GPU required must not construct a CPU engine"
        engine = _FakeSequenceEngine("cpu")
        cpu_engines.append(engine)
        return engine

    kwargs = dict(engine_factory=cpu_factory, gpu_engine_factory=lambda *a, **k: gpu)
    if mode == "required":
        kwargs["cpu_retry_runner"] = lambda: pytest.fail("GPU required must not retry on CPU")
    try:
        result = ge.execute_frame_sequence(
            params, np.zeros((64, 64), np.uint8), None, frames, 4, **kwargs)
    except ge.GPUExecutionError as error:
        result = error
    assert gpu.closed
    return result, frames_read, cpu_engines


@pytest.mark.parametrize("fail_at", [0, 2])
def test_constant_subset_auto_restarts_all_frames_on_cpu(monkeypatch, fail_at):
    outcome, reads, cpu = _constant_subset_sequence(monkeypatch, fail_at, "auto")
    assert not isinstance(outcome, Exception)
    assert outcome.results == [f"cpu:{i}" for i in range(4)]
    assert reads == [list(range(fail_at + 1)), list(range(4))]
    assert len(cpu) == 1 and cpu[0].closed
    meta = outcome.execution_meta
    assert meta["fallback_reason_key"] == "constant_template_roundoff"
    assert meta["fallback_reason_detail"] == {"frame": fail_at + 1}
    assert meta["discarded_gpu_frames"] == fail_at
    assert meta["cpu_fallback"] is True and meta["actual_backend"] == "cpu"
    assert meta["completed"] is True and meta["partial_results_published"] is False


@pytest.mark.parametrize("fail_at", [0, 2])
def test_constant_subset_required_never_retries_on_cpu(monkeypatch, fail_at):
    outcome, reads, cpu = _constant_subset_sequence(monkeypatch, fail_at, "required")
    assert isinstance(outcome, ge.GPUExecutionError)
    assert reads == [list(range(fail_at + 1))] and cpu == []
    meta = outcome.execution_meta
    assert meta["discarded_gpu_frames"] == fail_at
    assert meta["cpu_fallback"] is False and meta["actual_backend"] == "gpu"
    assert meta["completed"] is False and meta["partial_results_published"] is False


@pytest.mark.parametrize("lang", ["ja", "en"])
@pytest.mark.parametrize("fail_at", [0, 2])
@pytest.mark.parametrize("key", ["gpu_busy", "low_texture_frame", "constant_template_roundoff"])
def test_required_refusal_shows_cause_and_action_without_cpu(monkeypatch, lang, fail_at, key):
    import src.i18n as i18n
    monkeypatch.setattr(i18n, "_LANG", lang)
    params = _params("required", subpixel_method="icgn", icgn_interp="bspline5")
    plan = ge.GPUExecutionPlan("required", "gpu", "ready", frame_count=4,
                               runtime_python=sys.executable)
    monkeypatch.setattr(ge, "plan_gpu_execution", lambda *a, **k: plan)
    if key == "gpu_busy":
        inner = type("GPUDeviceBusyError", (RuntimeError,), {})("private device diagnostic")
    else:
        inner = GPUWorkerExecutionError("private worker diagnostic", worker_error_code=key)
    outer = RuntimeError("private wrapper diagnostic")
    outer.__cause__ = inner

    class GPU(_FakeSequenceEngine):
        def process_frame(self, frame):
            if self.process_calls == fail_at:
                raise outer
            return super().process_frame(frame)

    gpu = GPU("gpu")
    reads = []

    def frames():
        for index in range(4):
            reads.append(index)
            yield index

    forbidden = lambda *a, **k: pytest.fail("GPU required must not use CPU")
    with pytest.raises(ge.GPUExecutionError) as caught:
        ge.execute_frame_sequence(params, np.zeros((64, 64), np.uint8), None, frames, 4,
            engine_factory=forbidden, cpu_retry_runner=forbidden,
            gpu_engine_factory=lambda *a, **k: gpu)
    japanese = {
        "gpu_busy": "ほかのSHINARIの解析がGPUを使用中です。\n終了後に再実行してください。",
        "low_texture_frame": f"{fail_at + 1}枚目に模様の弱い探索窓がありました。\n解析範囲から無地の部分を外すとGPUで完走しやすくなります。",
        "constant_template_roundoff": f"{fail_at + 1}枚目に模様のない比較領域がありました。\n解析範囲または参照画像を見直してください。",
    }
    english = {
        "gpu_busy": "Another SHINARI analysis is using the GPU.\nRun again when it finishes.",
        "low_texture_frame": f"Frame {fail_at + 1} had a search window with too little texture.\nExcluding plain areas from the ROI helps the GPU finish.",
        "constant_template_roundoff": f"Frame {fail_at + 1} contains a subset with no texture.\nReview the ROI or reference image.",
    }
    if lang == "ja":
        expected = "GPU必須のため停止: " + japanese[key]
    else:
        body = english[key]
        expected = "Analysis stopped because “GPU required” is selected: " + body
    assert str(caught.value) == expected
    assert str(caught.value).count("\n") == 1
    assert "private" not in str(caught.value)
    assert reads == list(range(fail_at + 1)) and gpu.closed
    meta = caught.value.execution_meta
    assert meta["discarded_gpu_frames"] == fail_at
    assert meta["cpu_fallback"] is False and meta["completed"] is False
    assert meta["partial_results_published"] is False and meta["actual_backend"] == "gpu"


@pytest.mark.parametrize("lang", ["ja", "en"])
@pytest.mark.parametrize("detail,japanese,english", [
    pytest.param(
        {"subset_size": 21, "search_range": 64, "max_search_range": 63},
        "サブセット21 px・探索範囲64 pxはGPUの作業領域に収まりません。\n"
        "探索範囲を63 px以下にするとGPUを使えます。",
        "A 21 px subset with a 64 px search range does not fit the GPU work area.\n"
        "To use the GPU, set the search range to 63 px or less.",
        id="search-range-advice",
    ),
    pytest.param(
        {"subset_size": 107, "search_range": 1, "max_search_range": -1},
        "サブセット107 px・探索範囲1 pxはGPUの作業領域に収まりません。\n"
        "サブセットを105 px以下にするとGPUを使えます。",
        "A 107 px subset with a 1 px search range does not fit the GPU work area.\n"
        "To use the GPU, set the subset to 105 px or less.",
        id="subset-size-advice",
    ),
])
def test_geometry_compatibility_reason_keeps_both_advice_branches(
    monkeypatch, lang, detail, japanese, english,
):
    import src.i18n as i18n

    monkeypatch.setattr(i18n, "_LANG", lang)
    body = japanese if lang == "ja" else english
    prefix = "CPUで解析: " if lang == "ja" else "Running on the CPU: "
    # These are compatibility reason texts, not current geometry admission gates.
    assert ge.gpu_reason_body("geometry", detail) == body
    assert ge.gpu_reason_text("geometry", detail) == prefix + body
