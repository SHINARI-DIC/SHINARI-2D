"""Stateful wire and point policy tests; GPU arithmetic is mocked explicitly."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "gpu_worker"))
from src.gpu_worker.shinari_gpu_zncc import stateful_protocol as protocol
from src.gpu_worker.shinari_gpu_zncc.stateful_backend import (
    StatefulZNCCSession, _boundary, _fit_cross, _corrected_fit, _axis_fit)
from src.gpu_worker.shinari_gpu_zncc.contracts import ZNCCGeometry, CompactZNCCResult
from src.gpu_worker.shinari_gpu_zncc.icgn_reference import ICGNSettings, RefineResult


def arrays(n=2, ss=5):
    data = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in protocol.array_specs(n, ss).items()}
    data["point_ids"][:] = np.arange(n)
    data["templates"][:] = np.arange(ss*ss, dtype=np.float32).reshape(ss, ss)
    data["reference_centers"][:] = (12.25, 13.375)
    data["search_centers"][:] = (12.25, 13.375)
    data["offsets"][:] = (.25, .375)
    data["active"][:] = data["template_valid"][:] = 1
    return data


def meta(kind="init", mode="adaptive", epoch=0):
    data = dict(schema_version=1, session_id="test", signature="a"*64, frame_index=epoch)
    if kind == "update":
        data.update(from_epoch=epoch, to_epoch=epoch+1)
    else:
        data["state_epoch"] = epoch
    if kind == "init":
        data.update(mode=mode, global_motion_comp=False, icgn_fallback="nan")
    return data


class Store:
    def __init__(self, fail=False):
        self.staged = []
        self.fail = fail
        self.fences = 0
    def stage(self, rows, templates, rings, edges):
        self.staged.append((rows.copy(), templates.copy()))
    def fence(self):
        self.fences += 1
        if self.fail:
            raise RuntimeError("device failed")


def session(mode="adaptive", method="icgn", n=2):
    s = StatefulZNCCSession.__new__(StatefulZNCCSession)
    s.n, s.ss, s.image_shape, s.device_index = n, 5, (32, 32), 0
    s.geometry, s.method = ZNCCGeometry(5, 4), method
    s.metadata, s.mode = meta(mode=mode), mode
    s.state = protocol.freeze_arrays(arrays(n))
    s.slots = np.arange(n, dtype=np.int64)*2
    s.phase, s.epoch, s.frame_index = "awaiting_update", 0, 0
    s.failed = s.closed = False
    s._lock, s.store = threading.RLock(), Store()
    s.settings = ICGNSettings(seed_retry=False)
    return s


def compact(n=2, x=4, y=4):
    return CompactZNCCResult(np.full(n, x), np.full(n, y), np.full(n, .85, dtype=np.float32),
        np.tile(np.array([.85, .5, .6, .45, .65], dtype=np.float32), (n,1)),
        np.ones(n, dtype=bool), "cuda:0", n, 0,
        response_bounds=np.tile(np.array([0, 9, 0, 9], dtype=np.int32), (n,1)))


def test_nonfinite_frame_record_keeps_earlier_operation_and_separates_counts():
    s = session()
    s.matcher = SimpleNamespace(last_nonfinite_preprocessing=dict(
        method="dummy_nonfinite_propagation", affected_subsets=2,
        masked_response_cells=19, cpu_preprocessing_ms=1.25,
        cpu_real_image_correlation=False))
    s._capture_nonfinite_operation("match_seeded")
    # The score call can contain no missing pixels; the prior match still used
    # dummy preprocessing and its elapsed CPU time must remain in the record.
    s.matcher.last_nonfinite_preprocessing.update(method="none", affected_subsets=0,
        masked_response_cells=0, cpu_preprocessing_ms=0)
    s._capture_nonfinite_operation("score_seeded_positions")
    record = s._nonfinite_record()
    assert record["used"] and record["method"] == "dummy_nonfinite_propagation"
    assert record["operation_count"] == 2 and record["affected_subsets"] == 2
    assert record["masked_response_cells"] == 19 and record["cpu_preprocessing_ms"] == 1.25
    assert record["count_scope"] == "sum_over_operations_not_unique_points"
    assert record["cpu_real_image_correlation"] is False
    assert record["operations"][0]["method"] == "dummy_nonfinite_propagation"
    record["operations"][0]["affected_subsets"] = 999
    assert s._nonfinite_record()["affected_subsets"] == 2
    s._nonfinite_operations = []
    assert s._nonfinite_record()["used"] is False


@pytest.mark.parametrize("algorithm", ["cupy-fused-shared", "cupy-fused-global"])
def test_frame_record_uses_actual_compact_algorithm(monkeypatch, algorithm):
    """A normally shared matcher can also return a nonfinite global route."""
    s = session(method="parabola")
    s.phase, s.processed_frames, s.attempt_id = "ready", 0, "test-attempt"
    s.last_algorithm, s.last_kernel_ms = "", 0.0
    s.refiner = None
    result = replace(compact(), algorithm=algorithm)
    s.matcher = SimpleNamespace(cx=np.zeros(2), cy=np.zeros(2), patch_storage="shared",
        match_seeded=lambda *args, **kwargs: result)
    monkeypatch.setattr(s, "_bind", lambda active: None)
    rows = np.zeros((2, 14), dtype=np.float64)
    monkeypatch.setattr(s, "_rows", lambda *args: rows)
    assert s.execution_record()["last_algorithm"] == ""
    returned, ack = s.match(np.zeros(s.image_shape, np.float32), meta("match"), arrays())
    assert returned is rows
    protocol.verify_ack(ack, meta("match"), arrays())
    record = s.execution_record()
    assert record["last_algorithm"] == algorithm
    assert record["processed_frames"] == 1


def test_worker_stateful_reset_failure_cannot_ack_or_reinitialize():
    from src.gpu_worker.shinari_gpu_zncc import worker
    state = worker._WorkerState()
    class BrokenSession:
        def close(self): raise RuntimeError("CUDA fence failed")
    original = state.session = BrokenSession()
    state.handshake_complete = True
    state.stateful_arrays = {"templates": np.zeros((1, 3, 3), np.float32)}
    with pytest.raises(RuntimeError, match="CUDA fence failed"):
        state.reset()
    assert state.session is original and state.stateful_arrays
    with pytest.raises(worker._ProtocolViolation, match="already initialized"):
        state.initialize({})


def test_worker_legacy_reset_cleanup_policy_is_unchanged():
    from src.gpu_worker.shinari_gpu_zncc import worker
    state = worker._WorkerState()
    class BrokenSession:
        def close(self): raise RuntimeError("legacy cleanup failed")
    state.session = BrokenSession()
    state.reset()
    assert state.session is None


@pytest.mark.parametrize("key,value", [("frame_index", False), ("state_epoch", 0.0),
                                      ("schema_version", True), ("signature", "bad")])
def test_metadata_strict(key, value):
    m = meta(); m[key] = value
    with pytest.raises(ValueError):
        protocol.validate_metadata(m, "init")


def test_arrays_ack_and_immutable_snapshot():
    a = arrays()
    protocol.validate_state_arrays(a, 2, 5)
    frozen = protocol.freeze_arrays(a)
    ack = protocol.state_ack(meta(), frozen)
    protocol.verify_ack(ack, meta(), frozen)
    with pytest.raises(ValueError):
        frozen["templates"].flags.writeable = True
    for key, value in (("frame_index", False), ("state_epoch", 0.0)):
        bad = dict(ack); bad[key] = value
        with pytest.raises(ValueError):
            protocol.verify_ack(bad, meta(), frozen)
    a["templates"][0, 0, 0] += 1
    with pytest.raises(ValueError):
        protocol.verify_ack(ack, meta(), a)


@pytest.mark.parametrize("key,change", [
    ("point_ids", lambda a: a[::-1]), ("active", lambda a: a.astype(bool)),
    ("lost", lambda a: np.full_like(a, 2)),
    ("template_epochs", lambda a: np.full_like(a, -1))])
def test_array_schema_rejects_silent_conversion(key, change):
    a = arrays(); a[key] = change(a[key])
    with pytest.raises(ValueError):
        protocol.validate_state_arrays(a, 2, 5)


def test_partial_update_switches_only_dirty_slot_and_ack_after_fence():
    s = session(); old = s.state
    a = arrays(); a["update_mask"][1] = 1; a["template_epochs"][1] = 1
    a["templates"][1] += 3
    ack = s.update(meta("update"), a)
    protocol.verify_ack(ack, meta("update"), a)
    assert s.slots.tolist() == [0, 3] and s.store.fences == 1
    assert s.epoch == 1 and s.frame_index == 1 and s.phase == "ready"
    assert old["template_epochs"].tolist() == [0, 0]


def test_empty_update_advances_state_only():
    s = session("fixed")
    s.update(meta("update", mode="fixed"), arrays())
    assert s.epoch == 1 and s.slots.tolist() == [0, 2] and not s.store.staged


@pytest.mark.parametrize("change", ["generation", "unmasked", "resurrect", "repeat", "wrong_frame"])
def test_invalid_delta_poison_and_no_device_write(change):
    s = session(); a = arrays(); m = meta("update")
    if change == "generation": a["template_epochs"][0] = 1
    elif change == "unmasked": a["templates"][0] += 1
    elif change == "resurrect":
        previous = arrays(); previous["lost"][0] = 1; previous["active"][0] = 0
        s.state = protocol.freeze_arrays(previous)
    elif change == "repeat": s.phase = "ready"
    elif change == "wrong_frame": m["frame_index"] = 1
    with pytest.raises(ValueError): s.update(m, a)
    assert s.failed and not s.store.staged and s.epoch == 0


def test_update_failure_keeps_previous_published_state():
    s = session(); old = s.state; s.store.fail = True
    a = arrays(); a["update_mask"][0] = a["template_epochs"][0] = 1
    a["templates"][0] += 2
    with pytest.raises(RuntimeError): s.update(meta("update"), a)
    assert s.failed and s.state is old and s.slots.tolist() == [0, 2] and s.epoch == 0
    with pytest.raises(RuntimeError): s.update(meta("update"), a)


def test_sequential_replaces_lost_rows_too():
    s = session("sequential")
    a = arrays(); a["update_mask"][:] = a["template_epochs"][:] = 1
    a["lost"][1], a["active"][1] = 1, 0
    s.update(meta("update"), a)
    assert s.slots.tolist() == [1, 3]


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_scalar_fits_equal_product_math(method):
    from src.core.dic_engine import OpenCVBackend
    maps = [np.array([[.2,.4,.3],[.5,.9,.7],[.2,.6,.4]], np.float32),
            np.array([[.1,-.2,.3],[.2,.7,.6],[.1,.4,.2]], np.float32)]
    for a in maps:
        cross = [a[1,1],a[1,0],a[1,2],a[0,1],a[2,1]]
        expected = OpenCVBackend._subpixel_offset(a,1,1,method)
        assert np.asarray(_fit_cross(cross,method)).tobytes() == np.asarray(expected).tobytes()
    effective = "parabola" if method == "gaussian" else method
    expected = np.subtract(OpenCVBackend._subpixel_offset(maps[0],1,1,effective),
                           OpenCVBackend._subpixel_offset(maps[1],1,1,effective))
    assert np.asarray(_corrected_fit(maps[0],maps[1],method)).tobytes() == expected.tobytes()


def test_boundary_clipping_and_single_cell():
    assert _boundary(0,4,(0,9,0,9),(12,13),2,4,(32,32))
    assert not _boundary(4,4,(4,9,0,9),(2,13),2,4,(32,32))
    assert _boundary(4,4,(4,5,0,9),(2,13),2,4,(32,32))
    assert _axis_fit([.4,.2,.5],"parabola") == 0.0


class Refiner:
    def __init__(self, results):
        self.results, self.calls, self.precomp = results, [], object()
    def prepare_frame(self, image): return "frame"
    def refine_batch(self, prepared, shape, settings, precomp, rows, x, y, initial, valid, backend):
        self.calls.append((rows.copy(), x.copy(), y.copy(), initial.copy(), valid.copy(), backend))
        return self.results


def result(p, scores, statuses=None):
    n = len(scores)
    return RefineResult(np.asarray(p, dtype=np.float64), np.asarray(scores, dtype=np.float64),
        np.full(n, 3, np.int32), np.asarray(statuses if statuses is not None else [0]*n, dtype=np.uint8),
        np.ones(n, bool))


def test_adaptive_two_candidates_order_tie_translation_and_offset():
    s = session(n=1)
    a = arrays(1); a["search_centers"][:] = (13.25,13.375)
    rounded = np.rint(a["search_centers"]).astype(np.int64)
    # First seed (13,13) differs from integer peak (14,13).
    c = compact(1,5,4)
    s.refiner = Refiner(result([[.2,.01,.02,.3,.03,.04],[-.8,.01,.02,.3,.03,.04]],[.98,.98]))
    captured = []
    def score(image,seeds,positions,active,**kw):
        captured.append((positions.copy(), active.copy())); return np.array([.72],np.float32)
    s.matcher = SimpleNamespace(score_seeded_positions=score)
    rows = s._rows(np.zeros((32,32),np.float32),a,rounded,np.zeros((1,2),np.int64),np.ones(1,bool),c)
    call = s.refiner.calls[0]
    assert call[0].tolist() == [0,0] and call[1].tolist() == [13,14]
    assert not call[3].any() and call[5] == "cuda"
    assert rows[0,2] == 13.2+1.01*.25+.02*.375
    assert rows[0,5] == float(np.float32(.72))
    assert captured[0][0].tolist() == [[4,4]]


def test_adaptive_boundary_peak_still_tries_previous_seed():
    s = session(n=1); a = arrays(1)
    s.refiner = Refiner(result([[0,0,0,0,0,0]],[.99]))
    s.matcher = SimpleNamespace(score_seeded_positions=lambda *args,**kwargs:np.array([.7],np.float32))
    rows = s._rows(np.zeros((32,32),np.float32),a,np.array([[12,13]]),np.zeros((1,2),np.int64),np.ones(1,bool),compact(1,0,4))
    assert len(s.refiner.calls[0][0]) == 1 and rows[0,1] == 1


def test_ordinary_reject_nan_is_found_with_zero_score_and_zero_initial_seed():
    s = session("sequential", n=1); a = arrays(1)
    s.refiner = Refiner(result([[0]*6],[np.nan],[3]))
    rows = s._rows(np.zeros((32,32),np.float32),a,np.array([[12,13]]),np.zeros((1,2),np.int64),np.ones(1,bool),compact(1))
    assert rows[0,1] == 1 and rows[0,4] == 0 and np.isnan(rows[0,2])
    assert not s.refiner.calls[0][3].any()


def test_sequential_refinement_that_left_the_peak_is_rejected():
    # Worker 0.14.5: an integer peak is a start matched in this image, so a
    # translation change beyond 3 px along x or y is MOVED_FROM_START (11).
    s = session("sequential", n=1); a = arrays(1)
    s.refiner = Refiner(result([[3.5,0,0,0,0,0]],[.99]))
    rows = s._rows(np.zeros((32,32),np.float32),a,np.array([[12,13]]),np.zeros((1,2),np.int64),np.ones(1,bool),compact(1))
    assert rows[0,12] == 11 and rows[0,1] == 1 and rows[0,4] == 0 and np.isnan(rows[0,2])
    s.refiner = Refiner(result([[3.0,0,0,-3.0,0,0]],[.99]))
    rows = s._rows(np.zeros((32,32),np.float32),a,np.array([[12,13]]),np.zeros((1,2),np.int64),np.ones(1,bool),compact(1))
    assert rows[0,12] == 0 and rows[0,4] == .99 and np.isfinite(rows[0,2])


def test_adaptive_limits_only_the_integer_peak_candidate():
    # The tracked position is a prediction (its limit is the response window);
    # only the integer peak candidate carries the 3 px limit.
    s = session(n=1)
    a = arrays(1); a["search_centers"][:] = (13.25,13.375)
    rounded = np.rint(a["search_centers"]).astype(np.int64)
    s.refiner = Refiner(result([[3.5,0,0,0,0,0],[3.5,0,0,0,0,0]],[.98,.99]))
    s.matcher = SimpleNamespace(score_seeded_positions=lambda *args,**kwargs:np.array([.7],np.float32))
    s._rows(np.zeros((32,32),np.float32),a,rounded,np.zeros((1,2),np.int64),np.ones(1,bool),compact(1,5,4))
    assert s.refiner.results.status.tolist() == [0, 11]


def test_ordinary_boundary_reports_nan_without_refinement():
    s = session("fixed", n=1); a = arrays(1)
    s.refiner = Refiner(result([],[]))
    rows = s._rows(np.zeros((32,32),np.float32),a,np.array([[12,13]]),np.zeros((1,2),np.int64),np.ones(1,bool),compact(1,0,4))
    assert not s.refiner.calls and rows[0,1] == 1 and np.isnan(rows[0,4]) and rows[0,12] == 9


def test_worker_stateful_shared_memory_roundtrip_and_reset(monkeypatch):
    from multiprocessing import shared_memory
    from src.gpu_worker.shinari_gpu_zncc import worker, stateful_backend
    from src.gpu_worker.shinari_gpu_zncc.capability import CapabilityReport
    seen = []
    class FakeSession:
        def __init__(self, reference, centers, **kwargs):
            seen.append(kwargs)
        def execution_record(self): return {"fake_gpu": True}
        def match(self, image, metadata, data):
            rows = np.zeros((2,14), dtype=np.float64)
            rows[:,0] = [0,1]
            rows[:,2] = image[0,0]
            return rows, protocol.state_ack(metadata, data)
        def update(self, metadata, data): return protocol.state_ack(metadata, data)
        def close(self): seen.append("closed")
    monkeypatch.setattr(stateful_backend,"StatefulZNCCSession",FakeSession)
    values = arrays()
    values.update(reference=np.zeros((32,32),np.float32), centers=np.ones((2,2),np.float64),
                  current=np.zeros((32,32),np.float32), output=np.zeros((2,14),np.float64))
    shms, views, descriptors = [], {}, {}
    state = worker._WorkerState()
    state.handshake_complete = True
    state.capability = CapabilityReport(available=False,reason_code="test",detail="test",python="",platform="")
    try:
        for key, value in values.items():
            shm = shared_memory.SharedMemory(create=True,size=value.nbytes)
            shms.append(shm)
            views[key] = np.ndarray(value.shape,dtype=value.dtype,buffer=shm.buf)
            views[key][:] = value
            descriptors[key] = dict(name=shm.name,shape=list(value.shape),dtype=value.dtype.str,nbytes=value.nbytes)
        response = state.initialize(dict(image_shape=[32,32],image_dtype="float32",subset_count=2,
            subset_size=5,search_range=4,fused_threads=512,subpixel_method="parabola",
            stateful=meta(),shared_memory=descriptors))
        protocol.verify_ack(response["stateful_ack"],meta(),arrays())
        with pytest.raises(worker._ProtocolViolation): state.match({})
        views["current"][0,0] = 123
        matched = state.match_stateful({"stateful":meta("match")})
        assert views["output"][0,2] == 123
        protocol.verify_ack(matched["stateful_ack"],meta("match"),arrays())
        updated = state.update_stateful({"stateful":meta("update")})
        protocol.verify_ack(updated["stateful_ack"],meta("update"),arrays())
        state.reset()
        assert seen[-1] == "closed" and not state.stateful_arrays and not state.stateful_shms
    finally:
        state.close(); views.clear()
        for shm in shms:
            shm.close(); shm.unlink()


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
@pytest.mark.parametrize("corrected", [False, True])
@pytest.mark.parametrize("center", [(2,12),(29,12),(12,2),(12,29),(12,12)])
def test_current_patch_selection_and_fits_match_cpu(monkeypatch, method, corrected, center):
    """Mock only GPU correlation with OpenCV to isolate selection/fit policy."""
    import cv2
    from src.core.dic_engine import OpenCVBackend
    from src.gpu_worker.shinari_gpu_zncc import patch_correlation
    rng = np.random.default_rng(21)
    image = rng.normal(100,20,(32,32)).astype(np.float32)
    s = session("adaptive" if corrected else "fixed", method, n=1)
    x,y = center; half,sr = 2,4
    a = arrays(1)
    tmpl = image[y-half:y+half+1,x-half:x+half+1].copy()
    a["templates"][0] = tmpl
    a["self_maps"][0] = OpenCVBackend._reference_peak_maps(tmpl,image,x,y)
    x0,y0 = max(0,x-half-sr),max(0,y-half-sr)
    response = cv2.matchTemplate(image[y0:min(32,y+half+sr+1),x0:min(32,x+half+sr+1)],tmpl,cv2.TM_CCOEFF_NORMED)
    _,score,_,(mx,my) = cv2.minMaxLoc(response)
    lo_x,lo_y=x0-(x-half-sr),y0-(y-half-sr)
    px,py=mx+lo_x,my+lo_y
    cross=[response[my,mx],response[my,max(0,mx-1)],response[my,min(response.shape[1]-1,mx+1)],
           response[max(0,my-1),mx],response[min(response.shape[0]-1,my+1),mx]]
    c=CompactZNCCResult(np.array([px]),np.array([py]),np.array([score],np.float32),
        np.array([cross],np.float32),np.ones(1,bool),"cuda:0",1,0,
        response_bounds=np.array([[lo_x,lo_x+response.shape[1],lo_y,lo_y+response.shape[0]]]))
    def correlate(patches,templates,**kwargs):
        return np.stack([cv2.matchTemplate(p,t,cv2.TM_CCOEFF_NORMED) for p,t in zip(patches,templates)])
    monkeypatch.setattr(patch_correlation,"correlate_patch_pairs",correlate)
    got=s._peak_offsets(image,a,np.array([[x,y]]),c,[0],method,corrected)[0]
    if corrected:
        expected=OpenCVBackend._reference_corrected_offset(tmpl,image,x0+mx+half,y0+my+half,method,a["self_maps"][0])
    else:
        expected=list(OpenCVBackend._subpixel_offset(response,mx,my,method))
        if x==2: expected[0]=OpenCVBackend._image_edge_axis_offset(image,tmpl,x0+mx,y0+my,0,-1,method)
        if x==29: expected[0]=OpenCVBackend._image_edge_axis_offset(image,tmpl,x0+mx,y0+my,0,1,method)
        if y==2: expected[1]=OpenCVBackend._image_edge_axis_offset(image,tmpl,x0+mx,y0+my,1,-1,method)
        if y==29: expected[1]=OpenCVBackend._image_edge_axis_offset(image,tmpl,x0+mx,y0+my,1,1,method)
    assert np.asarray(got).tobytes() == np.asarray(expected).tobytes()


def test_cancellation_during_stage_poison_keeps_published_state():
    s=session(); old=s.state
    def cancelled(*args): raise KeyboardInterrupt()
    s.store.stage=cancelled
    a=arrays(); a["update_mask"][0]=a["template_epochs"][0]=1
    with pytest.raises(KeyboardInterrupt): s.update(meta("update"),a)
    assert s.failed and s.state is old and s.epoch == 0


@pytest.mark.parametrize("score,translation,updated,fail", [
    (.95,.95,False,0), (np.nextafter(.95,0),.95,True,0),
    (.4,.95,True,0), (np.nextafter(.4,0),.95,False,1),
    (.99,.95,False,0), (.99,np.nextafter(.95,0),True,0)])
def test_cpu_owned_threshold_equality_is_not_shifted(score,translation,updated,fail):
    """Exact CPU state decision at submitted GPU-result values, not GPU precision."""
    from src.core.dic_engine import DICEngine, DICParameters
    p=DICParameters(subset_size=15,step_size=32,search_range=4,subpixel_method="icgn",
        adaptive_reference=True,adaptive_update_threshold=.95,adaptive_min_correlation=.4,
        adaptive_max_fail=2,n_workers=1,extra={"intensity_mode":"native"})
    image=np.random.default_rng(42).normal(100,20,(64,64)).astype(np.float32)
    engine=DICEngine(p)
    try:
        engine.set_reference_image(image,(16,16,20,20))
        b=engine._backend
        assert len(b._a_pos)==1
        x,y=map(float,b._a_pos[0]); old=b._a_pos.copy()
        displacement=np.full((1,2),np.nan); scores=np.full(1,np.nan); positions=old.copy()
        mask=b._apply_adaptive_matches([(0,(x+.25,y+.125,score,translation))],image,
            displacement,scores,positions,7)
        assert bool(mask[0])==updated and int(b._a_fail[0])==fail
        assert not b._a_lost[0]
        if fail:
            assert b._a_pos.tobytes()==old.tobytes()
        else:
            assert b._a_pos[0,0]==x+.25
    finally:
        engine.close()
