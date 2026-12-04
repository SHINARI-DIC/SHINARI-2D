"""The qualification harness cannot pass on missing coverage or lose failures."""
import sys
from types import SimpleNamespace
import numpy as np
import pytest

from scripts.gpu_qualification import qualify_stateful_transitions as runner


def test_synthetic_cpu_fixtures_reach_all_declared_state_transitions():
    report=runner.cpu_fixtures()
    assert report["passed"] and len(report["cases"])==16
    assert {(r["method"],r["scenario"]) for r in report["cases"]} == {
        (m,s) for m in runner.METHODS for s in runner.SCENARIOS}


def test_report_keeps_completed_and_current_case_when_gpu_execution_raises(monkeypatch,tmp_path):
    report={}
    identity={"product_integration_hash":"test","worker_identity":{"test":True}}
    monkeypatch.setattr(runner,"_matrix_directory",lambda path:tmp_path)
    monkeypatch.setattr(runner,"_matrix_identity",lambda token:identity)
    monkeypatch.setattr(runner,"_matrix_write_report",lambda directory,value:report.update(value))
    def failure(identity,items):
        items.extend([{"scenario":"done","passed":True},{"scenario":"failed","passed":False}])
        raise RuntimeError("native failure")
    monkeypatch.setattr(runner,"transition_cases",failure)
    monkeypatch.setattr(sys,"argv",["runner","--output-dir",str(tmp_path),"--qualification-session","test"])
    assert runner.main()==1
    assert not report["passed"]
    assert report["error"]=={"type":"RuntimeError","message":"native failure"}
    assert report["transitions"]==[{"scenario":"done","passed":True},{"scenario":"failed","passed":False}]


@pytest.mark.parametrize("native_failure",[True,False])
def test_protocol_fixture_runs_all_three_failures_with_required_provider_arguments(monkeypatch,native_failure):
    providers=[]
    class Client:
        def __init__(self,pid):
            self._request_id=2;self._poisoned=False;self._owned_shm={"data":True}
            self.code=None;self._cancellation_check=None;self._stderr_log_path=None
            self._process=SimpleNamespace(pid=pid,poll=lambda:self.code)
        def match_stateful(self,*args,**kwargs):
            if self._poisoned: raise runner.GPUWorkerProtocolError("poisoned")
            self._request_id+=1
        def update_stateful(self,**kwargs):
            self._request_id+=1;self._poisoned=True;self.code=3;self._owned_shm.clear()
            if self._cancellation_check is not None and self._cancellation_check():
                raise runner.GPUWorkerCancelledError("cancelled")
            if not native_failure:
                raise runner.GPUWorkerProtocolError("timed out")
            reason="stale state epoch" if kwargs["from_epoch"] else "unmasked templates changed"
            raise runner.GPUWorkerExecutionError(reason,worker_error_type="ValueError")
    class Provider:
        def __init__(self,*,frame_count,project_root,timeout_s,expected_runtime_fingerprint):
            assert frame_count==1
            self._gpu_client=Client(1000+len(providers));providers.append(self)
        def initialize(self,ref,centers,p,*,stateful_state):
            assert not stateful_state["template_epochs"].any()
            self.n=len(centers)
        def match_stateful(self,*args,**kwargs):
            return np.zeros((self.n,14))
        def close(self): pass
    monkeypatch.setattr(runner,"Shinari2DZNCCProvider",Provider)
    report=runner.protocol_failures({"runtime_fingerprint":{"fake":True}})
    assert len(providers)==6 and len(report)==3
    assert all(r["passed"] for r in report)==native_failure
    if not native_failure:
        assert [r["passed"] for r in report]==[False,False,True]
    assert all(r["request_id_after"]==r["request_id_before"]+1 for r in report)
