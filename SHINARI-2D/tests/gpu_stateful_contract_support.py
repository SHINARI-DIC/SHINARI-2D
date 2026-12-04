"""Artificial reports for validator tests only; these never qualify a GPU."""
from __future__ import annotations
import copy
import hashlib
from scripts.gpu_qualification import qualification_stateful_contract as contract


def _record(candidate,frame,session='synthetic',method='bspline5'):
    expected='icgn' if method.startswith('bspline') else method
    return dict(selected_backend='cuda-fused',selected_engine='fused',fused_qualified=True,
        subpixel_method=expected,last_subpixel_method=expected,
        icgn=dict(interpolation=method,actual_device='cuda:0') if expected=='icgn' else None,
        numerical_mode='fast',input_dtype='float32',
        image_edge_policy='one_sided',last_actual_device='cuda:0',last_cpu_verified_subsets=0,
        session_failed=False,last_kernel_ms=1.,runtime_identity=copy.deepcopy(candidate['worker_identity']),
        worker_pid=101,processed_frames=frame,stateful=dict(schema_version=1,mode='adaptive',
        physical_rows=18,frame_index=frame,state_epoch=frame,session_id=session,signature='a'*64))


def _metrics(frames):
    from scripts.gpu_qualification.extension_contract import REQUIRED_FLAGS,EXTENSION_LIMITS
    return {**dict.fromkeys(REQUIRED_FLAGS,True),**dict.fromkeys(EXTENSION_LIMITS['icgn'],0.),
        'cpu_seconds':1.,'gpu_seconds':1.,'gpu_frames':frames,'gpu_points':frames*9,'valid_frames':[True]*frames}


def _event(changed=None,fail=None,lost=None):
    lost=[False]*9 if lost is None else lost
    return dict(crop_changed=[False]*9 if changed is None else changed,
        fail=[0]*9 if fail is None else fail,lost=lost,finite=[not v for v in lost])


def _gpu_events(cpu):
    events=copy.deepcopy(cpu);generations=[0]*9
    for frame,event in enumerate(events):
        mask=[int(v) for v in event['crop_changed']]
        generations=[a+b for a,b in zip(generations,mask)]
        event.update(gpu_update_mask=mask,gpu_template_epochs=generations.copy(),gpu_state_epoch=frame+1)
    return events


def _memory(frame=None):
    item=dict(host_rss_bytes=10000,gpu_memory=[dict(uuid='GPU-synthetic',used_mib=1,total_mib=1000)])
    if frame is not None: item.update(frame_index=frame,worker_pid=101,launcher_pid=99,
        worker_create_time=1000.,worker_rss_bytes=10000)
    return item


def _transitions(candidate):
    cases=[]
    for method in contract.METHODS:
        for scenario in contract.SCENARIOS:
            cpu=[]
            for i in range(3):
                changed=([True]*9 if scenario=='all_update' else
                    [True]+[False]*8 if scenario=='partial_update' else [False]*9)
                event=_event(changed)
                if scenario=='lost_then_restore':
                    event['fail'][0]=i+1
                    event['lost'][0]=i>=1
                    event['finite'][0]=i<1
                cpu.append(event)
            cases.append(dict(method=method,scenario=scenario,passed=True,
                coverage_cpu=True,coverage_gpu=True,gpu_masks_generations_match_cpu_crops=True,
                inputs_unchanged=True,input_sha256=list(contract.fixture_hashes('stateful_transitions',method,scenario)),
                metrics=_metrics(3),cpu_events=cpu,gpu_events=_gpu_events(cpu),last_provider_record=_record(candidate,3,method=method)))
    protocol=[]
    for kind,reason in (('stale_epoch','stale state epoch'),('unmasked_template','unmasked templates changed'),
                        ('cancel_update_after_send',None)):
        protocol.append(dict(kind=kind,passed=True,worker_stopped=True,client_poisoned=True,
            shared_buffers_released=True,expected_failure_received=True,worker_pid=101,new_worker_pid=102,
            fresh_worker_valid_points=9,request_id_before=2,request_id_after=3,
            reuse_error='GPUWorkerExecutionError' if reason else 'GPUWorkerCancelledError',expected_worker_reason=reason,
            worker_error_type='ValueError' if reason else None,detail=reason or 'cancelled',
            original_error='GPUWorkerExecutionError' if reason else 'GPUWorkerCancelledError',
            stage_boundary='worker_validation' if reason else 'request_sent_before_ack',worker_stderr='synthetic'))
    return dict(part='all',source_unchanged=True,transitions=cases,discard_and_restart=protocol)


def _long_case(name,candidate):
    gmc=name!='long';frames=3 if gmc else 1000
    points=[[float(23+32*(i%3)),float(23+32*(i//3))] for i in range(9)]
    cpu=[];states=[];generations=[0]*9
    for frame in range(frames):
        if gmc:
            event=_event()
            before=[[x+frame,y] for x,y in points]
            after=[[x+frame+1,y] for x,y in points]
            shift=(1,1,3)[frame]
            search=[[x+shift,y] for x,y in points]
            material=copy.deepcopy(points)
        else:
            changed=[frame%16<8]*9
            fail=[0]*9;lost=[False]*9
            if frame==250: fail[0]=1;changed[0]=False
            if frame>=746:
                fail[1]=frame-745;changed[1]=False;lost[1]=frame>=747
            event=_event(changed,fail,lost)
            before=after=copy.deepcopy(points);search=material=None
            shift=0
        event.update(frame_index=frame,positions_before=before,search_centres=search,
            material_before=material,material_after=material)
        cpu.append(event)
        generations=[a+int(b) for a,b in zip(generations,event['crop_changed'])]
        templates=[hashlib.sha256(f'{i}:{epoch}'.encode()).hexdigest() for i,epoch in enumerate(generations)]
        states.append(dict(_poi=copy.deepcopy(points),_poi0=copy.deepcopy(points),_a_pos=after,
            _a_template_offset=[[0.,0.]]*9,_gm_material_coordinates=material,
            _gm_last_transform=[[1.,0.,float(shift)],[0.,1.,0.]],last_search_centres=search,
            _a_fail=copy.deepcopy(event['fail']),_a_lost=copy.deepcopy(event['lost']),_sequential_lost=[False]*9,
            templates=templates,reference_sha256='f'*64,self_maps_sha256=None,
            gmc_anchor=['b'*64,'c'*64] if gmc else None,
            gmc={'source':'prepared_trajectory','accepted':frame!=1} if gmc else {}))
    common=dict(states=states,events=cpu,seconds=1.)
    gpu=copy.deepcopy(common)
    gpu.update(events=_gpu_events(cpu),records=[_record(candidate,i+1,name) for i in range(frames)],
        cleanup=dict(passed=True,worker_stopped=True,launcher_stopped=True,reported_workers_stopped=True,
            reported_worker_pids=[101],shared_buffers_released=True,device_lease_released=True),
        samples=[_memory(i) for i in ([0,2] if gmc else [0,*range(99,1000,100)])],after_cleanup=_memory())
    item=dict(name=name,frames=frames,passed=True,cpu=common,gpu=gpu,
        metrics=_metrics(frames),extra_state=dict(passed=True,errors=[],maximum_position_difference=0.),
        discrete_result_fields_equal=True,cpu_coverage=True,gpu_coverage=True,inputs_unchanged=True,memory_observed=True,
        input_sha256=list(contract.fixture_hashes('stateful_long',scenario=name)),gpu_before_initialization=_memory())
    if gmc: item['prepared_gmc_accepted']=[True,False,True]
    else: item['schedule']={'transient_failure':250,'permanent_loss':746}
    return item


def stateful_payload(case_id,*,source,runtime,token):
    """Return complete synthetic acceptance evidence for recorder-only tests."""
    candidate={**source,'runtime_fingerprint':runtime}
    report=dict(schema_version=1,case_id=case_id,created_at='2026-10-23T00:00:00+00:00',
        qualification_session=token,passed=True,runner_sha256=contract.runner_sha256(case_id),**copy.deepcopy(candidate))
    if case_id=='stateful_transitions': report.update(_transitions(candidate))
    elif case_id=='stateful_long':
        report.update(runner_unchanged=True,cases=[_long_case(name,candidate) for name in ('long','prepared_gmc_boundary')])
    else: raise ValueError('unknown synthetic stateful report')
    return report
