"""Fixed 1000-frame stateful CPU/CUDA comparison and prepared-GMC boundary.

Run in a fresh, isolated qualification process. Numerical limits come from the
existing extension contract; elapsed time and memory growth are diagnostic.
GPU memory is device-wide (other processes may contribute), not a leak proof.
The GMC case supplies known accepted/held estimates: it checks consumption of
that CPU-owned result, not the image-registration algorithm's success rate.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from src.core import gpu_execution as ge
from src.core.dic_engine import DICEngine
from src.core.global_motion import GlobalMotionEstimate
from scripts.gpu_selfcheck import _matrix_identity, _matrix_directory, _matrix_write_report
from scripts.gpu_qualification.qualify_reference_modes import _snapshot, _digest, compare
from scripts.gpu_qualification.qualify_stateful_transitions import fixture, ROI
from scripts.gpu_qualification.extension_contract import metrics_pass, EXTENSION_LIMITS
from scripts.gpu_qualification.detect_nvidia_gpu import _candidate_paths

LONG_FRAMES = 1000
EXTRA_FLOAT = ('_poi0', '_gm_last_transform', 'last_search_centres')


def long_fixture(count=LONG_FRAMES):
    if type(count) is not int or count < 24:
        raise ValueError('fixture needs at least 24 frames')
    p, ref, _ = fixture('no_update', 'bspline5')
    p.adaptive_min_correlation = .98
    p.adaptive_max_fail = 2
    rng = np.random.default_rng(20261025)
    patterns = [ref + rng.normal(0, .8, ref.shape).astype(np.float32) for _ in range(8)]
    frames = [patterns[min(i % 16, 7)] for i in range(count)]
    recovery, loss = count // 4, 3 * count // 4 - 4
    for index, x in ((recovery, 10), (loss, 42), (loss + 1, 42)):
        image = frames[index].copy()
        image[10:37, x:x+27] += rng.normal(0, 12, (27,27)).astype(np.float32)
        frames[index] = image
    return p, ref, frames, {'transient_failure': recovery, 'permanent_loss': loss}


def gmc_fixture():
    p, ref, _ = fixture('no_update', 'bspline5')
    p.global_motion_comp = True
    frames, estimates = [], []
    for dx, accepted, predicted in ((1, True, 1), (2, False, 1), (3, True, 3)):
        matrix = np.array([[1., 0., dx], [0., 1., 0.]])
        frames.append(cv2.warpAffine(ref, matrix, ref.shape[::-1], flags=cv2.INTER_CUBIC,
                                    borderMode=cv2.BORDER_REFLECT_101))
        estimates.append(GlobalMotionEstimate(np.array([[1.,0.,predicted],[0.,1.,0.]]), accepted))
    return p, ref, frames, estimates


def resource_sample(client=None, *, worker_pid=None, query_gpu=True):
    item = {'time_ns': time.time_ns(), 'host_pid': os.getpid(),
            'gpu_memory_scope': 'all_device_allocations_including_other_processes'}
    try:
        import psutil
        item['host_rss_bytes'] = int(psutil.Process().memory_info().rss)
        if client is not None and client._process is not None:
            # On Windows a venv python.exe can be a launcher for a distinct
            # Python process. The IPC reply identifies the process doing DIC.
            item['launcher_pid'] = client._process.pid
            if type(worker_pid) is not int or worker_pid <= 0:
                raise ValueError('an observed IPC worker PID is required for RSS')
            if client._process.poll() is not None:
                raise RuntimeError('worker launcher exited before RSS sampling')
            process = psutil.Process(worker_pid)
            item['worker_pid'] = worker_pid
            item['worker_create_time'] = process.create_time()
            item['worker_rss_bytes'] = int(process.memory_info().rss)
    except Exception as exc:
        item['rss_error'] = {'type': type(exc).__name__, 'message': str(exc)}
    if query_gpu:
        try:
            executable = next(p for p in _candidate_paths() if p.is_file())
            result = subprocess.run([str(executable), '--query-gpu=uuid,memory.used,memory.total',
                '--format=csv,noheader,nounits'], capture_output=True, text=True, encoding='utf-8',
                errors='replace', timeout=10, check=False,
                creationflags=int(getattr(subprocess, 'CREATE_NO_WINDOW', 0)))
            item['gpu_query'] = {'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
            rows = []
            if result.returncode != 0:
                raise RuntimeError('nvidia-smi memory query failed')
            for line in result.stdout.splitlines():
                uuid, used, total = (part.strip() for part in line.split(','))
                rows.append({'uuid': uuid, 'used_mib': int(used), 'total_mib': int(total)})
            if not rows:
                raise RuntimeError('nvidia-smi returned no GPU memory rows')
            item['gpu_memory'] = rows
        except Exception as exc:
            item['gpu_memory_error'] = {'type': type(exc).__name__, 'message': str(exc)}
    return item


def worker_cleanup(client, provider, observed_workers):
    """Observe both launcher and IPC workers; never terminate processes here."""
    launcher_stopped = client._process is None or client._process.poll() is not None
    empty = not client._owned_shm
    released = provider._gpu_client is None and provider._device_lease is None
    detail = {}
    try:
        # psutil.Process.is_running also detects PID reuse through create_time.
        reported_stopped = bool(observed_workers) and all(not p.is_running() for p in observed_workers.values())
    except Exception as exc:
        reported_stopped = False
        detail['error'] = {'type': type(exc).__name__, 'message': str(exc)}
    stopped = launcher_stopped and reported_stopped
    return dict(passed=bool(stopped and empty and released), worker_stopped=bool(stopped),
        launcher_stopped=bool(launcher_stopped), reported_workers_stopped=bool(reported_stopped),
        reported_worker_pids=sorted(observed_workers), shared_buffers_released=bool(empty),
        device_lease_released=bool(released), **detail)


def _full_snapshot(engine):
    state = _snapshot(engine)
    backend = engine._backend
    for key in EXTRA_FLOAT:
        a = getattr(backend, key, None)
        state[key] = None if a is None else np.array(a, copy=True)
    state['reference_sha256'] = _digest(backend._ref)
    state['self_maps_sha256'] = None if backend._a_peak_self is None else [_digest(a) for a in backend._a_peak_self]
    anchor = backend._global_motion_external_anchor
    state['gmc_anchor'] = None if anchor is None else [_digest(anchor[0]), _digest(anchor[1])]
    return state


def run_observed(params, reference, frames, mode, evidence, estimates=None, *, resources=True):
    """Keep partial evidence even if execute_frame_sequence raises."""
    evidence.update(states=[], records=[], events=[], samples=[], cleanup={'passed': False})
    clients, providers, observed_workers = [], [], {}
    p = replace(params, extra={**params.extra, 'gpu_execution': {'mode': mode}})
    def instrument(engine):
        original = engine.process_frame
        def process(image, **kwargs):
            index = len(evidence['states'])
            before = _full_snapshot(engine)
            if estimates is not None:
                kwargs['global_motion_transform'] = estimates[index]
            result = original(image, **kwargs)
            after = _full_snapshot(engine)
            evidence['states'].append(after)
            backend = engine._backend
            changed = [a != b for a,b in zip(before['templates'], after['templates'])]
            event = {'frame_index': index, 'crop_changed': changed,
                'fail': backend._a_fail.tolist(), 'lost': backend._a_lost.tolist(),
                'finite': np.isfinite(result.displacements).reshape(-1,2).all(axis=1).tolist(),
                'search_centres': None if backend.last_search_centres is None else backend.last_search_centres.copy(),
                'positions_before': before['_a_pos'], 'material_before': before['_gm_material_coordinates'],
                'material_after': after['_gm_material_coordinates']}
            if mode == 'required':
                provider = backend._zncc_provider
                client = provider._gpu_client
                if not clients:
                    clients.append(client); providers.append(provider)
                event.update(gpu_update_mask=backend._gpu_last_update_mask.tolist(),
                    gpu_template_epochs=backend._gpu_template_epochs.tolist(),
                    gpu_state_epoch=int(backend._gpu_state_epoch))
                record = dict(engine.execution_record)
                evidence['records'].append(record)
                worker_pid = record.get('worker_pid')
                if type(worker_pid) is not int or worker_pid <= 0:
                    raise ValueError('GPU execution record has no worker PID')
                if worker_pid not in observed_workers:
                    import psutil
                    observed_workers[worker_pid] = psutil.Process(worker_pid)
                if resources and (index == 0 or (index+1) % 100 == 0 or index == len(frames)-1):
                    evidence['samples'].append({'frame_index': index, **resource_sample(client,worker_pid=worker_pid)})
            evidence['events'].append(event)
            if resources and ((index+1) % 100 == 0 or index == len(frames)-1):
                print(mode, index+1, '/', len(frames), flush=True)
            return result
        engine.process_frame = process
        return engine
    started = time.perf_counter()
    try:
        return ge.execute_frame_sequence(p, reference, ROI, lambda:iter(frames), len(frames),
            engine_factory=lambda *a,**k:instrument(DICEngine(*a,**k)),
            gpu_engine_factory=lambda *a,**k:instrument(ge.create_gpu_engine(*a,**k)))
    finally:
        evidence['seconds'] = time.perf_counter()-started
        if mode == 'required' and clients:
            client, provider = clients[0], providers[0]
            evidence['cleanup'] = worker_cleanup(client,provider,observed_workers)
            log = getattr(client, '_stderr_log_path', None)
            evidence['worker_stderr'] = log.read_text(encoding='utf-8', errors='replace') if log is not None and log.is_file() else None
        elif mode == 'cpu':
            evidence['cleanup'] = {'passed': True, 'scope': 'execute_frame_sequence CPU close'}
        if resources:
            evidence['after_cleanup'] = resource_sample(query_gpu=mode=='required')


def long_coverage(events, schedule, count):
    if len(events) != count or any(len(e['lost']) != 9 for e in events):
        return False
    t, lost = schedule['transient_failure'], schedule['permanent_loss']
    counts = [sum(e['crop_changed']) for e in events]
    return bool(any(c == 0 for c in counts) and any(c == 9 for c in counts)
        and any(0 < c < 9 for c in counts)
        and events[t]['fail'][0] == 1 and not events[t]['lost'][0]
        and events[t+1]['fail'][0] == 0 and events[t+1]['finite'][0]
        and not events[lost]['lost'][1] and events[lost+1]['lost'][1]
        and all(e['lost'][1] and not e['finite'][1] for e in events[lost+1:])
        and all(not flag for i,flag in enumerate(events[-1]['lost']) if i != 1))


def gmc_coverage(events, estimates):
    if len(events) != 3:
        return False
    # During the held map, use last measured positions and leave material
    # coordinates unchanged. On recovery, consume the new accepted map.
    hold, recovered = events[1], events[2]
    expected = recovered['material_before'] @ estimates[2].transform[:,:2].T + estimates[2].transform[:,2]
    return bool(np.array_equal(hold['search_centres'], hold['positions_before'])
        and np.array_equal(hold['material_before'], hold['material_after'])
        and np.array_equal(recovered['search_centres'], expected)
        and all(all(e['finite']) and not any(e['lost']) for e in events))


def compare_extra_state(cpu, gpu, *, require_generations=True):
    limit = EXTENSION_LIMITS['icgn']['state_position_px']
    okay = len(cpu['states']) == len(gpu['states']) > 0
    max_difference = 0.0
    errors = []
    for index,(a,b,ce,gevent) in enumerate(zip(cpu['states'], gpu['states'], cpu['events'], gpu['events'])):
        for key in EXTRA_FLOAT:
            x,y = a[key],b[key]
            valid = x is None and y is None
            if x is not None and y is not None and x.shape == y.shape:
                valid = np.array_equal(np.isfinite(x),np.isfinite(y))
                paired = np.isfinite(x)&np.isfinite(y)
                if paired.any():
                    difference = float(np.max(np.abs(x[paired].astype(float)-y[paired].astype(float))))
                    max_difference = max(max_difference,difference)
                    valid &= difference <= limit
            if not valid: errors.append({'frame':index,'field':key});okay=False
        for key in ('reference_sha256','self_maps_sha256','gmc_anchor'):
            if a[key] != b[key]: errors.append({'frame':index,'field':key});okay=False
        for key in ('crop_changed','fail','lost','finite'):
            if ce[key] != gevent[key]: errors.append({'frame':index,'field':key});okay=False
    if require_generations:
        generations=np.zeros(9,np.int64)
        for index,(ce,event) in enumerate(zip(cpu['events'],gpu['events'])):
            expected = [int(x) for x in ce['crop_changed']]
            generations += expected
            if (event.get('gpu_update_mask') != expected
                    or event.get('gpu_template_epochs') != generations.tolist()
                    or event.get('gpu_state_epoch') != index+1):
                errors.append({'frame':index,'field':'GPU masks/generations'});okay=False
    return {'passed':bool(okay),'maximum_position_difference':max_difference,'errors':errors}


def _jsonable(value):
    if isinstance(value,np.ndarray): return _jsonable(value.tolist())
    if isinstance(value,np.generic): return _jsonable(value.item())
    if isinstance(value,dict): return {k:_jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [_jsonable(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value): return str(value)
    return value


def qualify_case(name, identity, item):
    if name == 'long':
        p,ref,frames,schedule = long_fixture()
        estimates = None
        check = lambda e:long_coverage(e,schedule,LONG_FRAMES)
        item['schedule'] = schedule
    else:
        p,ref,frames,estimates = gmc_fixture()
        check = lambda e:gmc_coverage(e,estimates)
        item['prepared_gmc_accepted'] = [e.accepted for e in estimates]
    item.update(name=name,passed=False,frames=len(frames),cpu={},gpu={})
    hashes=[_digest(ref),*map(_digest,frames)]
    item['input_sha256']=hashes
    cpu=run_observed(p,ref,frames,'cpu',item['cpu'],estimates)
    item['gpu_before_initialization']=resource_sample()
    gpu=run_observed(p,ref,frames,'required',item['gpu'],estimates)
    metrics=compare(cpu,gpu,item['cpu']['states'],item['gpu']['states'],item['gpu']['records'],len(frames))
    metrics.update(cpu_seconds=item['cpu']['seconds'],gpu_seconds=item['gpu']['seconds'])
    metrics['source_unchanged']=(ge._product_integration_hash(ROOT)==identity['product_integration_hash']
        and ge._expected_runtime_identity(ROOT)==identity['worker_identity'])
    extra=compare_extra_state(item['cpu'],item['gpu'])
    # The common comparator covers twelve continuous arrays. The remaining
    # saved fields are discrete and require exact bytes/None and affine flags.
    discrete=True
    for a,b in zip(cpu.results,gpu.results):
        for key in ('progressive_subset_size','correction_source'):
            x,y=getattr(a,key),getattr(b,key)
            discrete &= (x is None and y is None) or (x is not None and y is not None
                and x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes())
        discrete &= a.strain_from_affine == b.strain_from_affine
    samples=item['gpu']['samples']
    memory_observed=bool(samples and all(s.get('host_rss_bytes',0)>0 and s.get('worker_rss_bytes',0)>0
        and s.get('gpu_memory') for s in samples) and item['gpu']['after_cleanup'].get('gpu_memory'))
    item.update(metrics=metrics,extra_state=extra,discrete_result_fields_equal=bool(discrete),
        cpu_coverage=check(item['cpu']['events']),gpu_coverage=check(item['gpu']['events']),
        inputs_unchanged=hashes==[_digest(ref),*map(_digest,frames)],memory_observed=memory_observed)
    item['passed']=bool(metrics_pass(metrics,icgn=True) and extra['passed'] and discrete
        and item['cpu_coverage'] and item['gpu_coverage'] and item['inputs_unchanged']
        and memory_observed and item['gpu']['cleanup']['passed'])
    print(name,'PASS' if item['passed'] else 'FAIL',flush=True)


def cpu_fixtures():
    p,ref,frames,schedule=long_fixture(32)
    long={}
    run_observed(p,ref,frames,'cpu',long,resources=False)
    p,ref,frames,estimates=gmc_fixture()
    gmc={}
    run_observed(p,ref,frames,'cpu',gmc,estimates,resources=False)
    return {'passed':long_coverage(long['events'],schedule,32) and gmc_coverage(gmc['events'],estimates),
        'scope':'32-frame CPU fixture only, not 1000-frame or GPU qualification',
        'long':long,'gmc':gmc,'schedule':schedule}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--qualification-session')
    parser.add_argument('--cpu-fixtures',action='store_true')
    args=parser.parse_args(argv)
    if args.cpu_fixtures:
        path=args.output_dir.resolve()
        if not any(path.is_relative_to(ROOT/name) for name in ('tmp','work')):
            raise ValueError('CPU fixture output must stay under product work/tmp')
        path.mkdir(parents=True,exist_ok=False)
        report=cpu_fixtures()
        (path/'fixtures.json').write_text(json.dumps(_jsonable(report),indent=2,allow_nan=False),encoding='utf-8')
        return 0 if report['passed'] else 1
    directory=_matrix_directory(args.output_dir)
    if (directory/'case_stateful_long.json').exists(): raise ValueError('report already exists')
    identity=_matrix_identity(args.qualification_session)
    report={'schema_version':1,'case_id':'stateful_long',**identity,
        'created_at':datetime.now(timezone.utc).isoformat(),'passed':False,'cases':[],
        'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':__doc__,'memory_acceptance':'availability and cleanup only; no leak bound or timing threshold',
        'state_scope':'CPU-owned positions, original grid, offsets, loss/fail, template bytes, self maps, reference image, GMC material/map/anchor/search; GPU mask and generations',
        'state_exclusions':'implementation-specific IC-GN precompute caches; automatic GMC detector internals are not covered by prepared estimates'}
    try:
        for name in ('long','prepared_gmc_boundary'):
            item={'name':name,'passed':False};report['cases'].append(item)
            qualify_case(name,identity,item)
        report['passed']=len(report['cases'])==2 and all(item['passed'] for item in report['cases'])
    except Exception as exc:
        report['error']={'type':type(exc).__name__,'message':str(exc)}
        chain=[]
        cause=exc.__cause__ or exc.__context__
        seen={id(exc)}
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            chain.append({'type':type(cause).__name__,'message':str(cause),
                          'execution_meta':getattr(cause,'execution_meta',None)})
            cause=cause.__cause__ or cause.__context__
        report['error_causes']=chain
        report['error_execution_meta']=getattr(exc,'execution_meta',None)
        traceback.print_exc()
    finally:
        report['runner_unchanged']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==report['runner_sha256']
        report['passed'] &= report['runner_unchanged']
        _matrix_write_report(directory,_jsonable(report))
    return 0 if report['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
