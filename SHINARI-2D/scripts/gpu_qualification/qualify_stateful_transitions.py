"""Small real CPU/CUDA state-transition and worker-discard qualification.

Run only in the existing isolated qualification session. Synthetic data are
created in memory; this tool does not alter product or user settings. GPU
timings are diagnostic. Cancellation proves request submission followed by
discard before ACK, not that a particular CUDA kernel had already started.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from src.core import gpu_execution as ge
from src.core.dic_engine import DICEngine, DICParameters
from src.gpu.provider import Shinari2DZNCCProvider
from src.gpu.worker_client import GPUWorkerCancelledError, GPUWorkerExecutionError, GPUWorkerProtocolError
from scripts.gpu_selfcheck import _matrix_identity, _matrix_directory, _matrix_write_report
from scripts.gpu_qualification.qualify_reference_modes import _snapshot, _digest, compare
from scripts.gpu_qualification.extension_contract import metrics_pass

ROI = (16, 16, 96, 96)
SCENARIOS = ("no_update", "all_update", "partial_update", "lost_then_restore")
METHODS = ("parabola", "gaussian", "bspline3", "bspline5")


def fixture(name, method):
    rng = np.random.default_rng(20261024)
    ref = cv2.GaussianBlur(rng.normal(120, 30, (128,128)).astype(np.float32), (0,0), .8)
    p = DICParameters(subset_size=15, search_range=4, step_size=32,
        subpixel_method="icgn" if method.startswith("bspline") else method,
        icgn_interp=method if method.startswith("bspline") else "bspline5",
        icgn_reject_zncc=.05, adaptive_reference=True, n_workers=1,
        adaptive_update_threshold=.9999, adaptive_min_correlation=.4,
        adaptive_max_fail=2, extra={"intensity_mode":"native"})
    frames = []
    for _ in range(3):
        noise = rng.normal(0, .8, ref.shape).astype(np.float32)
        image = ref.copy()
        if name == "all_update":
            image += noise
        elif name == "partial_update":
            image[10:37,10:37] += noise[10:37,10:37]
        elif name == "lost_then_restore":
            p.adaptive_update_threshold, p.adaptive_min_correlation = .99, .98
            image[10:37,10:37] += 10*noise[10:37,10:37]
        elif name != "no_update":
            raise ValueError(name)
        frames.append(image)
    if name == "lost_then_restore":
        frames[-1] = ref.copy()
    return p, ref, frames


def _run_observed(params, reference, frames, mode):
    states, records, evidence = [], [], []
    p = replace(params, extra={**params.extra,"gpu_execution":{"mode":mode}})
    def instrument(engine):
        original = engine.process_frame
        def process(*args, **kwargs):
            before = _snapshot(engine)
            result = original(*args, **kwargs)
            after = _snapshot(engine)
            states.append(after)
            backend = engine._backend
            inferred = [a != b for a,b in zip(before["templates"],after["templates"])]
            evidence.append({"crop_changed":inferred,
                "fail":backend._a_fail.tolist(), "lost":backend._a_lost.tolist(),
                "finite":np.isfinite(result.displacements).reshape(-1,2).all(axis=1).tolist(),
                "gpu_update_mask":backend._gpu_last_update_mask.tolist() if mode=="required" else None,
                "gpu_template_epochs":backend._gpu_template_epochs.tolist() if mode=="required" else None,
                "gpu_state_epoch":int(backend._gpu_state_epoch) if mode=="required" else None})
            if mode == "required": records.append(dict(engine.execution_record))
            return result
        engine.process_frame = process
        return engine
    outcome = ge.execute_frame_sequence(p, reference, ROI, lambda:iter(frames),len(frames),
        engine_factory=lambda *a,**k:instrument(DICEngine(*a,**k)),
        gpu_engine_factory=lambda *a,**k:instrument(ge.create_gpu_engine(*a,**k)))
    return outcome,states,records,evidence


def coverage(name, evidence):
    counts = [sum(row["crop_changed"]) for row in evidence]
    n = len(evidence[0]["lost"])
    if name == "no_update": return counts == [0]*3 and not any(evidence[-1]["lost"])
    if name == "all_update": return counts == [n]*3 and not any(evidence[-1]["lost"])
    if name == "partial_update": return all(0 < c < n for c in counts) and not any(evidence[-1]["lost"])
    return (evidence[0]["fail"][0] == 1 and not evidence[0]["lost"][0]
        and evidence[1]["lost"][0] and evidence[2]["lost"][0]
        and not evidence[1]["finite"][0] and not evidence[2]["finite"][0]
        and not any(evidence[-1]["lost"][1:]))


def cpu_fixtures():
    reports=[]
    for method in METHODS:
        for name in SCENARIOS:
            p,ref,frames=fixture(name,method)
            _,_,_,events=_run_observed(p,ref,frames,"cpu")
            reports.append({"method":method,"scenario":name,"coverage":coverage(name,events),"events":events})
    return {"passed":all(r["coverage"] for r in reports),"cases":reports}


def transition_cases(identity, reports=None):
    if reports is None: reports=[]
    for method in METHODS:
        for name in SCENARIOS:
            p,ref,frames=fixture(name,method)
            input_hashes=[_digest(ref),*map(_digest,frames)]
            item={"method":method,"scenario":name,"passed":False,"input_sha256":input_hashes}
            reports.append(item)
            started=time.perf_counter()
            cpu,cs,_,ce=_run_observed(p,ref,frames,"cpu")
            cpu_seconds=time.perf_counter()-started
            item["cpu_events"]=ce
            started=time.perf_counter()
            gpu,gs,records,events=_run_observed(p,ref,frames,"required")
            gpu_seconds=time.perf_counter()-started
            metrics=compare(cpu,gpu,cs,gs,records,len(frames))
            metrics.update(cpu_seconds=cpu_seconds,gpu_seconds=gpu_seconds)
            metrics["source_unchanged"]=(ge._product_integration_hash(ROOT)==identity["product_integration_hash"]
                and ge._expected_runtime_identity(ROOT)==identity["worker_identity"])
            mask_ok=all(e["gpu_update_mask"]==[int(x) for x in c["crop_changed"]]
                for e,c in zip(events,ce))
            generations=np.zeros(len(events[0]["lost"]),np.int64)
            for frame,e in enumerate(events):
                generations+=np.asarray(e["gpu_update_mask"],np.int64)
                mask_ok &= e["gpu_template_epochs"]==generations.tolist() and e["gpu_state_epoch"]==frame+1
            unchanged=input_hashes==[_digest(ref),*map(_digest,frames)]
            passed=bool(metrics_pass(metrics,icgn=p.subpixel_method=="icgn")
                and coverage(name,ce) and coverage(name,events) and mask_ok and unchanged)
            item.update({"passed":passed,"metrics":metrics,
                "coverage_cpu":coverage(name,ce),"coverage_gpu":coverage(name,events),
                "gpu_masks_generations_match_cpu_crops":bool(mask_ok),"inputs_unchanged":unchanged,
                "input_sha256":input_hashes,"cpu_events":ce,"gpu_events":events,
                "last_provider_record":records[-1]})
            print(method,name,"PASS" if passed else "FAIL",flush=True)
    return reports


def protocol_failures(identity, results=None):
    """Real worker errors and cancellation after writing a request, before ACK."""
    p,ref,_=fixture("all_update","bspline5")
    cpu=DICEngine(p)
    cpu.set_reference_image(ref,ROI)
    # A CPU-only engine has no provider and therefore no GPU generation array.
    # This fixture describes a new worker's first reference, before any update.
    cpu._backend._gpu_template_epochs=np.zeros(len(cpu._backend._poi0),dtype=np.int64)
    initial=cpu._backend._gpu_state_snapshot()
    centers=cpu._backend._poi0.copy()
    cpu.close()
    if results is None: results=[]
    for failure in ("stale_epoch","unmasked_template","cancel_update_after_send"):
        provider=Shinari2DZNCCProvider(project_root=ROOT,timeout_s=60,frame_count=1,
            expected_runtime_fingerprint=identity["runtime_fingerprint"])
        old_pid=None
        item={"kind":failure,"passed":False}
        results.append(item)
        try:
            provider.initialize(ref,centers,p,stateful_state=initial)
            client=provider._gpu_client
            old_pid=client._process.pid
            data={k:v.copy() for k,v in initial.items()}
            client.match_stateful(ref,state=data,frame_index=0,state_epoch=0)
            request_before=client._request_id
            kwargs=dict(state=data,frame_index=0,from_epoch=0,to_epoch=1)
            if failure=="stale_epoch": kwargs.update(from_epoch=1,to_epoch=2)
            elif failure=="unmasked_template": data["templates"][0,0,0]+=1
            else:
                data["update_mask"][:]=1;data["template_epochs"][:]=1
                data["templates"]+=np.float32(.1)
                baseline=client._request_id
                client._cancellation_check=lambda:client._request_id>baseline
            error=None
            try:
                client.update_stateful(**kwargs)
            except (GPUWorkerExecutionError,GPUWorkerProtocolError,GPUWorkerCancelledError) as exc:
                error=exc
            # Disable callback so a reuse rejection cannot merely be a second cancellation.
            client._cancellation_check=None
            reuse=None
            try: client.match_stateful(ref,state=initial,frame_index=0,state_epoch=0)
            except (GPUWorkerExecutionError,GPUWorkerProtocolError,GPUWorkerCancelledError) as exc: reuse=exc
            item.update(original_error=None if error is None else type(error).__name__,
                detail=None if error is None else str(error), reuse_error=None if reuse is None else type(reuse).__name__,
                worker_error_type=getattr(error,"worker_error_type",None),
                request_id_before=request_before,request_id_after=client._request_id,
                worker_pid=old_pid,worker_stopped=client._process.poll() is not None,
                client_poisoned=client._poisoned,shared_buffers_released=not client._owned_shm,
                stage_boundary="request_sent_before_ack" if failure.startswith("cancel") else "worker_validation")
            log=getattr(client,"_stderr_log_path",None)
            item["worker_stderr"]=log.read_text(encoding="utf-8",errors="replace") if log is not None and log.is_file() else None
            expected_reason={"stale_epoch":"stale state epoch", "unmasked_template":"unmasked templates changed"}.get(failure)
            expected_error=(isinstance(error,GPUWorkerCancelledError) if failure.startswith("cancel") else
                isinstance(error,GPUWorkerExecutionError) and getattr(error,"worker_error_type",None)=="ValueError"
                and expected_reason in str(error))
            item["expected_worker_reason"]=expected_reason
            item["expected_failure_received"]=bool(expected_error)
            item["passed"]=bool(expected_error and reuse is not None and item["worker_stopped"]
                and item["client_poisoned"] and item["shared_buffers_released"]
                and client._request_id==request_before+1)
        finally:
            provider.close()
        # A new provider reacquires the official device lock and starts a fresh worker.
        fresh=Shinari2DZNCCProvider(project_root=ROOT,timeout_s=60,frame_count=1,
            expected_runtime_fingerprint=identity["runtime_fingerprint"])
        try:
            fresh.initialize(ref,centers,p,stateful_state=initial)
            rows=fresh.match_stateful(ref,state=initial,frame_index=0,state_epoch=0)
            item["new_worker_pid"]=fresh._gpu_client._process.pid
            item["fresh_worker_valid_points"]=int(np.count_nonzero(np.isfinite(rows[:,2])))
            item["passed"] &= item["new_worker_pid"]!=old_pid and item["fresh_worker_valid_points"]>0
        finally: fresh.close()
        print(failure,"PASS" if item["passed"] else "FAIL",flush=True)
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--qualification-session")
    parser.add_argument("--cpu-fixtures",action="store_true")
    parser.add_argument("--part",choices=("all","transitions","protocol"),default="all")
    args=parser.parse_args()
    if args.cpu_fixtures:
        destination=args.output_dir.resolve()
        if not any(destination.is_relative_to(ROOT/name) for name in ("tmp","work")):
            raise ValueError("CPU fixture output must stay under product work/tmp")
        destination.mkdir(parents=True,exist_ok=False)
        report=cpu_fixtures()
        (destination/"fixtures.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print("CPU fixtures", "PASS" if report["passed"] else "FAIL")
        return 0 if report["passed"] else 1
    directory=_matrix_directory(args.output_dir)
    if (directory/"case_stateful_transitions.json").exists():
        raise ValueError("state transition report already exists")
    identity=_matrix_identity(args.qualification_session)
    report={"schema_version":1,"case_id":"stateful_transitions","created_at":datetime.now(timezone.utc).isoformat(),
        **identity,"passed":False,"threshold_scope":"fixed finite margin fixtures; no claim of CPU/CUDA branch equality at floating-point threshold ties",
        "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"part":args.part}
    try:
        report["transitions"]=[]
        report["discard_and_restart"]=[]
        if args.part in ("all","transitions"):
            transition_cases(identity,report["transitions"])
        if args.part in ("all","protocol"):
            protocol_failures(identity,report["discard_and_restart"])
        report["source_unchanged"]=(ge._product_integration_hash(ROOT)==identity["product_integration_hash"]
            and ge._expected_runtime_identity(ROOT)==identity["worker_identity"])
        expected_transitions=16 if args.part in ("all","transitions") else 0
        expected_protocol=3 if args.part in ("all","protocol") else 0
        report["passed"]=bool(report["source_unchanged"]
            and len(report["transitions"])==expected_transitions
            and len(report["discard_and_restart"])==expected_protocol
            and all(r["passed"] for r in report["transitions"])
            and all(r["passed"] for r in report["discard_and_restart"]))
    except BaseException as exc:
        report["error"]={"type":type(exc).__name__,"message":str(exc)}
        traceback.print_exc()
    finally:
        _matrix_write_report(directory,report)
    return 0 if report["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
