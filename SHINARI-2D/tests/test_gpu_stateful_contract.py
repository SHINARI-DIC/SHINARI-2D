"""Artificial evidence tests, never a claim of CUDA qualification."""
import copy
import pytest
from scripts.gpu_qualification.qualification_stateful_contract import validate_stateful_report
from tests.gpu_stateful_contract_support import stateful_payload

SOURCE=dict(product_integration_hash='a'*64,worker_identity={'source_hash':'b'*64},product_environment={'test':True})
RUNTIME={'gpu_uuid':'synthetic'}
CANDIDATE={**SOURCE,'runtime_fingerprint':RUNTIME}


def test_raw_state_schema_accepts_actual_small_cpu_observation():
    from scripts.gpu_qualification import qualify_stateful_long as runner
    from scripts.gpu_qualification.qualification_stateful_contract import _state_pairs
    observations=runner._jsonable(runner.cpu_fixtures())
    for name,frames,gmc in (('long',32,False),('gmc',3,True)):
        data=observations[name]
        _state_pairs(data,copy.deepcopy(data),frames,gmc)


@pytest.mark.parametrize('case_id',['stateful_transitions','stateful_long'])
def test_complete_artificial_report_and_explicit_failure(case_id):
    report=stateful_payload(case_id,source=SOURCE,runtime=RUNTIME,token='test')
    assert validate_stateful_report(case_id,report,CANDIDATE,'test')
    report['passed']=False
    assert validate_stateful_report(case_id,report,CANDIDATE,'test') is False


@pytest.mark.parametrize('damage',['hash','runner','part','timeout','reuse_type','solver','generation','coverage','numeric','boolean_epoch'])
def test_transition_pass_flag_cannot_hide_corrupted_evidence(damage):
    report=stateful_payload('stateful_transitions',source=SOURCE,runtime=RUNTIME,token='test')
    if damage=='hash': report['transitions'][0]['input_sha256'][0]='f'*64
    if damage=='runner': report['runner_sha256']='f'*64
    if damage=='part': report['part']='protocol'
    if damage=='timeout': report['discard_and_restart'][0]['original_error']='GPUWorkerProtocolError'
    if damage=='reuse_type': report['discard_and_restart'][0]['reuse_error']='GPUWorkerProtocolError'
    if damage=='solver': report['transitions'][0]['last_provider_record']['subpixel_method']='icgn'
    if damage=='generation': report['transitions'][0]['gpu_events'][0]['gpu_template_epochs'][0]=1
    if damage=='coverage': report['transitions'][1]['cpu_events'][0]['crop_changed']=[False]*9
    if damage=='numeric': report['transitions'][0]['metrics']['displacement_px']=100
    if damage=='boolean_epoch': report['transitions'][0]['gpu_events'][0]['gpu_state_epoch']=True
    with pytest.raises(ValueError): validate_stateful_report('stateful_transitions',report,CANDIDATE,'test')


@pytest.mark.parametrize('damage',['short','cleanup','gmc','raw_state','source','memory',
    'launcher_memory','worker_creation','live_reported_worker','cleanup_pid','template_history'])
def test_long_pass_flag_cannot_hide_corrupted_evidence(damage):
    report=stateful_payload('stateful_long',source=SOURCE,runtime=RUNTIME,token='test')
    long,gmc=report['cases']
    if damage=='short': long['gpu']['states'].pop()
    if damage=='cleanup': long['gpu']['cleanup']['worker_stopped']=False
    if damage=='gmc': gmc['gpu']['events'][1]['material_after'][0][0]+=1
    if damage=='raw_state': long['gpu']['states'][600]['_a_pos'][0][0]+=1
    if damage=='source': long['gpu']['records'][500]['runtime_identity']['source_hash']='x'
    if damage=='memory': long['gpu']['samples'][2]['worker_pid']=999
    if damage=='launcher_memory':
        for sample in long['gpu']['samples']: sample['worker_pid']=sample['launcher_pid']
    if damage=='worker_creation': long['gpu']['samples'][2]['worker_create_time']+=1
    if damage=='live_reported_worker': long['gpu']['cleanup']['reported_workers_stopped']=False
    if damage=='cleanup_pid': long['gpu']['cleanup']['reported_worker_pids']=[99]
    if damage=='template_history': long['gpu']['states'][2]['templates']=long['gpu']['states'][1]['templates']
    with pytest.raises(ValueError): validate_stateful_report('stateful_long',report,CANDIDATE,'test')
