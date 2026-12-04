"""Recheck stateful qualification evidence; no DIC or GPU execution here.

An explicitly failed, correctly identified report returns False. Claimed
success must satisfy all fixed evidence checks; malformed evidence raises
ValueError instead of trusting the runner's top-level pass flag.
"""
from __future__ import annotations
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

CASE_IDS = ('stateful_transitions', 'stateful_long')
IDENTITY_KEYS = ('product_integration_hash', 'worker_identity', 'product_environment', 'runtime_fingerprint')
METHODS = ('parabola', 'gaussian', 'bspline3', 'bspline5')
SCENARIOS = ('no_update', 'all_update', 'partial_update', 'lost_then_restore')


def _need(condition, message):
    if not condition:
        raise ValueError('stateful report: ' + message)


def _same(a, b):
    try:
        return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)
    except (ValueError, TypeError):
        return False


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _number(value, minimum=0.0, maximum=math.inf):
    return type(value) in (int,float) and math.isfinite(value) and minimum <= value <= maximum


def _hash(value):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def runner_sha256(case_id):
    _need(case_id in CASE_IDS,'unknown case ID')
    path=Path(__file__).with_name('qualify_'+case_id+'.py')
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=20)
def fixture_hashes(case_id, method=None, scenario=None):
    # Only deterministic image generation and hashing: never run an engine.
    from scripts.gpu_qualification.qualify_reference_modes import _digest
    if case_id=='stateful_transitions':
        from scripts.gpu_qualification.qualify_stateful_transitions import fixture
        _,ref,frames=fixture(scenario,method)
    else:
        from scripts.gpu_qualification.qualify_stateful_long import long_fixture,gmc_fixture
        _,ref,frames,_=(long_fixture() if scenario=='long' else gmc_fixture())
    return tuple([_digest(ref),*map(_digest,frames)])


def _events(events, frames, *, gpu):
    _need(isinstance(events,list) and len(events)==frames,'event count')
    for i,event in enumerate(events):
        _need(isinstance(event,dict),'event object')
        for key in ('crop_changed','lost','finite'):
            value=event.get(key)
            _need(isinstance(value,list) and len(value)==9 and all(type(v) is bool for v in value),'event '+key)
        value=event.get('fail')
        _need(isinstance(value,list) and len(value)==9 and all(_integer(v) for v in value),'failure counters')
        if gpu:
            for key in ('gpu_update_mask','gpu_template_epochs'):
                value=event.get(key)
                _need(isinstance(value,list) and len(value)==9 and all(_integer(v) for v in value),'event '+key)
            _need(all(v in (0,1) for v in event['gpu_update_mask']),'binary update mask')
            _need(type(event.get('gpu_state_epoch')) is int and event['gpu_state_epoch']==i+1,'state epoch')


def _event_pairs(cpu,gpu,frames):
    _events(cpu,frames,gpu=False);_events(gpu,frames,gpu=True)
    generations=np.zeros(9,np.int64)
    for a,b in zip(cpu,gpu):
        for key in ('crop_changed','fail','lost','finite'):
            _need(a[key]==b[key],'CPU/GPU '+key+' differs')
        mask=[int(v) for v in a['crop_changed']]
        generations+=mask
        _need(b['gpu_update_mask']==mask and b['gpu_template_epochs']==generations.tolist(),'update mask/generations')


def _record(record,candidate,frames,method='bspline5'):
    _need(isinstance(record,dict),'missing CUDA record')
    _need(record.get('selected_backend')=='cuda-fused' and record.get('numerical_mode')=='fast'
        and record.get('input_dtype')=='float32' and record.get('image_edge_policy')=='one_sided'
        and isinstance(record.get('last_actual_device'),str)
        and re.fullmatch(r'cuda:\d+',record['last_actual_device']) is not None
        and type(record.get('last_cpu_verified_subsets')) is int and record['last_cpu_verified_subsets']==0
        and record.get('session_failed') is False and _number(record.get('last_kernel_ms'),minimum=0)
        and record['last_kernel_ms']>0,'mixed/invalid CUDA execution record')
    _need(_same(record.get('runtime_identity'),candidate['worker_identity']),'worker source identity')
    expected='icgn' if method.startswith('bspline') else method
    _need(record.get('selected_engine')=='fused' and record.get('fused_qualified') is True
        and record.get('subpixel_method')==expected and record.get('last_subpixel_method')==expected,
        'wrong GPU solver')
    if expected=='icgn':
        detail=record.get('icgn',{})
        _need(isinstance(detail,dict) and detail.get('interpolation')==method
            and detail.get('actual_device')==record['last_actual_device'],'wrong IC-GN interpolation/device')
    else:
        _need(record.get('icgn') is None,'unexpected IC-GN record')
    _need(_integer(record.get('worker_pid'),1) and type(record.get('processed_frames')) is int
        and record['processed_frames']==frames,'worker frame count')
    state=record.get('stateful',{})
    _need(type(state.get('schema_version')) is int and state['schema_version']==1
        and state.get('mode')=='adaptive' and type(state.get('physical_rows')) is int and state['physical_rows']==18
        and type(state.get('frame_index')) is int and state['frame_index']==frames
        and type(state.get('state_epoch')) is int and state['state_epoch']==frames
        and isinstance(state.get('session_id'),str) and bool(state['session_id'])
        and _hash(state.get('signature')),'stateful execution identity/generation')


def _metrics(item,frames,icgn):
    from scripts.gpu_qualification.extension_contract import metrics_pass
    metrics=item.get('metrics')
    _need(metrics_pass(metrics,icgn=icgn),'fixed numerical/flag limits')
    _need(metrics['gpu_frames']==frames and metrics['gpu_points']==9*frames,'GPU observation counts')
    _need(metrics.get('valid_frames')==[True]*frames,'finite result coverage')


def _transitions(payload,candidate):
    from scripts.gpu_qualification.qualify_stateful_transitions import coverage
    _need(payload.get('part')=='all' and payload.get('source_unchanged') is True,'full transition report required')
    items=payload.get('transitions')
    _need(isinstance(items,list) and len(items)==16,'sixteen transition cases required')
    _need([(i.get('method'),i.get('scenario')) for i in items if isinstance(i,dict)]
        ==[(m,s) for m in METHODS for s in SCENARIOS],'transition case order/identity')
    for item in items:
        m,s=item['method'],item['scenario']
        _need(all(item.get(k) is True for k in ('passed','coverage_cpu','coverage_gpu',
            'gpu_masks_generations_match_cpu_crops','inputs_unchanged')),'transition declared flags')
        _need(item.get('input_sha256')==list(fixture_hashes('stateful_transitions',m,s)),'transition fixed inputs')
        _metrics(item,3,m.startswith('bspline'))
        a,b=item.get('cpu_events'),item.get('gpu_events')
        _event_pairs(a,b,3)
        _need(coverage(s,a) and coverage(s,b),'transition scenario was not exercised')
        _record(item.get('last_provider_record'),candidate,3,m)
    failures=payload.get('discard_and_restart')
    names=('stale_epoch','unmasked_template','cancel_update_after_send')
    _need(isinstance(failures,list) and len(failures)==3
        and [i.get('kind') for i in failures if isinstance(i,dict)]==list(names),'three ordered protocol cases required')
    for item in failures:
        cancel=item['kind']==names[-1]
        reason={'stale_epoch':'stale state epoch','unmasked_template':'unmasked templates changed'}.get(item['kind'])
        _need(all(item.get(k) is True for k in ('passed','worker_stopped','client_poisoned',
            'shared_buffers_released','expected_failure_received')),'protocol failure/release evidence')
        _need(item.get('original_error')==('GPUWorkerCancelledError' if cancel else 'GPUWorkerExecutionError')
            and item.get('reuse_error')==item['original_error'],'native failure/poisoned reuse type')
        _need(item.get('stage_boundary')==('request_sent_before_ack' if cancel else 'worker_validation'),'protocol boundary')
        if not cancel:
            _need(item.get('worker_error_type')=='ValueError' and item.get('expected_worker_reason')==reason
                and isinstance(item.get('detail'),str) and reason in item['detail'],'native validation reason')
        _need(_integer(item.get('request_id_before')) and _integer(item.get('request_id_after'))
            and item['request_id_after']==item['request_id_before']+1,'request was not sent exactly once')
        _need(_integer(item.get('worker_pid'),1) and _integer(item.get('new_worker_pid'),1)
            and item['worker_pid']!=item['new_worker_pid'] and _integer(item.get('fresh_worker_valid_points'),1)
            and item['fresh_worker_valid_points']<=9,'fresh process failed to match')


def _memory(sample,*,worker=False):
    _need(isinstance(sample,dict) and _integer(sample.get('host_rss_bytes'),1),'RSS observation')
    if worker:
        _need(_integer(sample.get('worker_pid'),1) and _integer(sample.get('worker_rss_bytes'),1)
            and _integer(sample.get('launcher_pid'),1) and _number(sample.get('worker_create_time'))
            and sample['worker_create_time']>0,'worker RSS')
    rows=sample.get('gpu_memory')
    _need(isinstance(rows,list) and len(rows)>0,'GPU memory observation')
    for row in rows:
        _need(isinstance(row,dict) and isinstance(row.get('uuid'),str) and bool(row['uuid'])
            and _integer(row.get('used_mib')) and _integer(row.get('total_mib'),1)
            and row['used_mib']<=row['total_mib'],'GPU memory row')
    _need(len({r['uuid'] for r in rows})==len(rows),'duplicate GPU memory row')


def _state_pairs(cpu,gpu,frames,gmc):
    from scripts.gpu_qualification.extension_contract import EXTENSION_LIMITS
    shapes={'_poi':(9,2),'_a_pos':(9,2),'_a_template_offset':(9,2),'_poi0':(9,2),
        '_gm_last_transform':(2,3),'_gm_material_coordinates':(9,2),'last_search_centres':(9,2)}
    a,b=cpu.get('states'),gpu.get('states')
    _need(isinstance(a,list) and isinstance(b,list) and len(a)==len(b)==frames,'full state sequence')
    for index,(left,right) in enumerate(zip(a,b)):
        _need(isinstance(left,dict) and isinstance(right,dict),'state object')
        for key,shape in shapes.items():
            if not gmc and key in ('_gm_material_coordinates','last_search_centres'):
                _need(key in left and key in right and left[key] is None and right[key] is None,'unexpected GMC state')
                continue
            try:
                x,y=np.asarray(left[key],float),np.asarray(right[key],float)
            except (KeyError,TypeError,ValueError) as exc:
                raise ValueError('stateful report: missing numeric state') from exc
            _need(x.shape==y.shape==shape and np.isfinite(x).all() and np.isfinite(y).all()
                and float(np.max(np.abs(x-y)))<=EXTENSION_LIMITS['icgn']['state_position_px'],'numeric state mismatch')
        for key,eventkey in (('_a_fail','fail'),('_a_lost','lost')):
            _need(_same(left.get(key),cpu['events'][index][eventkey])
                and _same(right.get(key),gpu['events'][index][eventkey]),'raw state/event mismatch')
        _need(_same(left.get('_sequential_lost'),[False]*9)
            and _same(right.get('_sequential_lost'),[False]*9),'unexpected sequential state')
        for key in ('templates','reference_sha256','self_maps_sha256','gmc_anchor','gmc'):
            _need(key in left and key in right and _same(left[key],right[key]),'reference/GMC exact state mismatch')
        _need(isinstance(left['templates'],list) and len(left['templates'])==9
            and all(_hash(v) for v in left['templates']) and _hash(left['reference_sha256']),'reference hashes')
        if index:
            for sequence,observed in ((a,cpu),(b,gpu)):
                changed=[x!=y for x,y in zip(sequence[index-1]['templates'],sequence[index]['templates'])]
                _need(changed==observed['events'][index]['crop_changed'],'template hashes/update history disagree')
                _need(_same(observed['events'][index].get('positions_before'),sequence[index-1]['_a_pos']),
                    'position snapshot order')
        if gmc:
            _need(left['gmc']=={'source':'prepared_trajectory','accepted':index!=1},'prepared GMC acceptance')
            for state,observed in ((left,cpu),(right,gpu)):
                event=observed['events'][index]
                _need(_same(event.get('material_after'),state['_gm_material_coordinates'])
                    and _same(event.get('search_centres'),state['last_search_centres']),'GMC state/event mismatch')


def _long(payload,candidate):
    from scripts.gpu_qualification.qualify_stateful_long import long_coverage,gmc_coverage,gmc_fixture
    _need(payload.get('runner_unchanged') is True,'long runner changed during run')
    items=payload.get('cases')
    _need(isinstance(items,list) and len(items)==2
        and [i.get('name') for i in items if isinstance(i,dict)]==['long','prepared_gmc_boundary'],'long case identities')
    for item in items:
        gmc=item['name']!='long';frames=3 if gmc else 1000
        _need(type(item.get('frames')) is int and item['frames']==frames,'fixed sequence length')
        _need(all(item.get(k) is True for k in ('passed','cpu_coverage','gpu_coverage','inputs_unchanged',
            'memory_observed','discrete_result_fields_equal')),'long declared flags')
        _need(item.get('input_sha256')==list(fixture_hashes('stateful_long',scenario=item['name'])),'long fixed inputs')
        _metrics(item,frames,True)
        cpu,gpu=item.get('cpu'),item.get('gpu')
        _need(isinstance(cpu,dict) and isinstance(gpu,dict),'missing observed sequences')
        _need(_number(cpu.get('seconds')) and _number(gpu.get('seconds')),'sequence elapsed times')
        _event_pairs(cpu.get('events'),gpu.get('events'),frames)
        _need([e.get('frame_index') for e in cpu['events']]==list(range(frames))
            and [e.get('frame_index') for e in gpu['events']]==list(range(frames)),'frame indices')
        _state_pairs(cpu,gpu,frames,gmc)
        extra=item.get('extra_state',{})
        _need(extra.get('passed') is True and extra.get('errors')==[]
            and _number(extra.get('maximum_position_difference'),maximum=.03),'extra state report')
        if gmc:
            _need(item.get('prepared_gmc_accepted')==[True,False,True],'GMC success/hold/recovery sequence')
            estimates=gmc_fixture()[3]
            for observed in (cpu,gpu):
                events=[{**e,**{k:np.asarray(e[k],float) for k in
                    ('search_centres','positions_before','material_before','material_after')}} for e in observed['events']]
                _need(gmc_coverage(events,estimates),'prepared GMC responsibility boundary')
        else:
            schedule={'transient_failure':250,'permanent_loss':746}
            _need(item.get('schedule')==schedule and long_coverage(cpu['events'],schedule,1000)
                and long_coverage(gpu['events'],schedule,1000),'long lifecycle coverage')
        records=gpu.get('records')
        _need(isinstance(records,list) and len(records)==frames,'CUDA frame records')
        for i,record in enumerate(records): _record(record,candidate,i+1)
        _need(len({(r['worker_pid'],r['stateful']['session_id'],r['stateful']['signature']) for r in records})==1,'session changed within sequence')
        cleanup=gpu.get('cleanup',{})
        _need(all(cleanup.get(k) is True for k in ('passed','worker_stopped','launcher_stopped',
            'reported_workers_stopped','shared_buffers_released','device_lease_released'))
            and cleanup.get('reported_worker_pids')==[records[0]['worker_pid']],'worker cleanup')
        samples=gpu.get('samples')
        expected=[0,2] if gmc else [0,*range(99,1000,100)]
        _need(isinstance(samples,list) and [s.get('frame_index') for s in samples]==expected,'memory sample schedule')
        for sample in samples:
            _memory(sample,worker=True)
            _need(sample['worker_pid']==records[0]['worker_pid'],'memory sampled the wrong worker')
        _need(len({(s['launcher_pid'],s['worker_create_time']) for s in samples})==1,
              'sampled process identity changed within sequence')
        _memory(gpu.get('after_cleanup'));_memory(item.get('gpu_before_initialization'))


def validate_stateful_report(case_id,payload,candidate,token)->bool:
    _need(case_id in CASE_IDS and isinstance(payload,dict) and isinstance(candidate,dict),'unknown report')
    _need(type(payload.get('schema_version')) is int and payload['schema_version']==1
        and payload.get('case_id')==case_id and type(payload.get('passed')) is bool
        and isinstance(payload.get('created_at'),str) and bool(payload['created_at'].strip())
        and isinstance(token,str) and bool(token) and payload.get('qualification_session')==token,'schema/session')
    _need(all(k in candidate and k in payload and _same(payload[k],candidate[k]) for k in IDENTITY_KEYS),'source/environment identity')
    _need(payload.get('runner_sha256')==runner_sha256(case_id),'fixed runner SHA')
    if payload['passed'] is False:
        return False
    _need('error' not in payload,'success report contains an error')
    try:
        (_transitions if case_id=='stateful_transitions' else _long)(payload,candidate)
    except (KeyError,TypeError,IndexError,AttributeError,OverflowError) as exc:
        raise ValueError('stateful report: malformed nested evidence') from exc
    return True
