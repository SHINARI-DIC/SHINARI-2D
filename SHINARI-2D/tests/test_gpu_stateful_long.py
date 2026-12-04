"""Bounded CPU coverage and failure-evidence tests for the long CUDA runner."""
import copy
from types import SimpleNamespace
import numpy as np
import pytest
from scripts.gpu_qualification import qualify_stateful_long as runner


def test_cpu_fixture_reaches_update_hold_transient_recovery_loss_and_gmc_hold():
    report=runner.cpu_fixtures()
    assert report['passed']
    assert len(report['long']['states'])==32 and len(report['gmc']['states'])==3
    events=copy.deepcopy(report['long']['events'])
    events[report['schedule']['transient_failure']+1]['fail'][0]=1
    assert not runner.long_coverage(events,report['schedule'],32)


def test_partial_evidence_and_native_error_survive_failed_long_run(monkeypatch,tmp_path):
    captured={}
    monkeypatch.setattr(runner,'_matrix_directory',lambda path:tmp_path)
    monkeypatch.setattr(runner,'_matrix_identity',lambda token:{'worker_identity':{'test':True}})
    monkeypatch.setattr(runner,'_matrix_write_report',lambda directory,report:captured.update(report))
    def fail(name,identity,item):
        item.update(cpu={'events':[{'frame':0}]},gpu={'events':[{'frame':0}]})
        raise RuntimeError('original GPU error')
    monkeypatch.setattr(runner,'qualify_case',fail)
    assert runner.main(['--output-dir',str(tmp_path),'--qualification-session','test'])==1
    assert captured['error']=={'type':'RuntimeError','message':'original GPU error'}
    assert captured['cases'][0]['gpu']['events']==[{'frame':0}]
    assert not captured['passed']


def test_extra_state_gate_rejects_wrong_generation_or_missing_state():
    report=runner.cpu_fixtures()
    cpu=report['long'];gpu=copy.deepcopy(cpu)
    generations=np.zeros(9,np.int64)
    for index,event in enumerate(gpu['events']):
        mask=[int(v) for v in event['crop_changed']];generations+=mask
        event.update(gpu_update_mask=mask,gpu_template_epochs=generations.tolist(),gpu_state_epoch=index+1)
    assert runner.compare_extra_state(cpu,gpu)['passed']
    gpu['events'][10]['gpu_template_epochs'][0]+=1
    assert not runner.compare_extra_state(cpu,gpu)['passed']
    assert not runner.compare_extra_state({'states':[],'events':[]},{'states':[],'events':[]})['passed']


@pytest.mark.parametrize('launcher_pid',[101,99])
def test_resource_sample_uses_ipc_worker_not_windows_launcher(monkeypatch,launcher_pid):
    import psutil
    sampled=[]
    def process(pid=None):
        sampled.append(pid)
        return SimpleNamespace(memory_info=lambda:SimpleNamespace(rss=4000 if pid==99 else 90000),
                               create_time=lambda:1234.)
    monkeypatch.setattr(psutil,'Process',process)
    client=SimpleNamespace(_process=SimpleNamespace(pid=launcher_pid,poll=lambda:None))
    result=runner.resource_sample(client,worker_pid=101,query_gpu=False)
    assert result['launcher_pid']==launcher_pid and result['worker_pid']==101
    assert result['worker_rss_bytes']==90000 and result['worker_create_time']==1234.
    assert sampled==[None,101]


def test_missing_ipc_pid_cannot_fall_back_to_launcher_memory():
    client=SimpleNamespace(_process=SimpleNamespace(pid=99,poll=lambda:None))
    result=runner.resource_sample(client,query_gpu=False)
    assert result['rss_error']['type']=='ValueError'
    assert 'worker_rss_bytes' not in result


@pytest.mark.parametrize('worker_alive,passed',[(False,True),(True,False)])
def test_cleanup_also_requires_reported_worker_to_stop(worker_alive,passed):
    client=SimpleNamespace(_process=SimpleNamespace(pid=99,poll=lambda:0),_owned_shm=[])
    provider=SimpleNamespace(_gpu_client=None,_device_lease=None)
    result=runner.worker_cleanup(client,provider,{101:SimpleNamespace(is_running=lambda:worker_alive)})
    assert result['passed'] is passed and result['worker_stopped'] is passed
    assert result['launcher_stopped'] is True and result['reported_worker_pids']==[101]
