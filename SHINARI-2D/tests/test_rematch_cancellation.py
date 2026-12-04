"""Stop optional image-candidate preparation without publishing partial work."""
import copy
import multiprocessing
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core import correlation_rematch as rematch
from src.core import correction, parallel_batch, gpu_execution
from src.core.dic_engine import DICEngine, DICParameters, DICResult, OpenCVBackend


def _result():
    y, x = np.indices((7, 7), dtype=np.float64)
    z = np.zeros_like(x)
    return DICResult(displacements=np.stack((z, z), axis=-1),
                     correlation=np.full_like(z, .8), exx=z.copy(), eyy=z.copy(), exy=z.copy(),
                     grid_x=x*10+50, grid_y=y*10+50,
                     affine_dudx=z.copy(), affine_dudy=z.copy(),
                     affine_dvdx=z.copy(), affine_dvdy=z.copy())


def _prepare(monkeypatch, *, cancel=None, stop_after=None, last_only=False):
    result = _result()
    before = copy.deepcopy(result)
    state = dict(points=0, cancelled=False)
    response = np.full((41, 41), -1., dtype=np.float32)
    response[20, 20] = .95
    monkeypatch.setattr(cv2, "matchTemplate", lambda *args: response.copy())
    monkeypatch.setattr(rematch, "_original_score", lambda *args: .8)
    flags = np.ones((7, 7), bool)
    if last_only:
        flags[:] = False
        flags[-1, -1] = True
    monkeypatch.setattr(correction, "detect_outliers_nmt", lambda *args, **kwargs: flags.copy())

    class Backend:
        _peak_on_response_boundary = staticmethod(OpenCVBackend._peak_on_response_boundary)
        @staticmethod
        def _icgn_precompute_at(image, tx, ty, subset_size):
            state['points'] += 1
            return (False,)
        @staticmethod
        def _icgn_refine(*args):
            if stop_after is not None and state['points'] >= stop_after:
                state['cancelled'] = True
            return 0., 0., 0., 0., 0., 0., .99, True

    image = np.zeros((300, 300), np.float32)
    callback = cancel if stop_after is None else lambda: state['cancelled']
    evidence = rematch.prepare_rematch_evidence(
        result, backend=Backend(), ref=image, current=image,
        coefficients=image.astype(np.float64), precomputations=None,
        poi0=np.column_stack((result.grid_x.ravel(), result.grid_y.ravel())),
        subset_size=13, search_radius=20, icgn=(50, 1e-4, .5, 'bspline5', 'nan'),
        is_cancelled=callback)
    for name in rematch._SOURCE_FIELDS:
        np.testing.assert_array_equal(getattr(result, name), getattr(before, name))
    return evidence, state, result


@pytest.mark.parametrize('last_only', [False, True])
def test_cancel_during_first_point_discards_all_candidate_evidence(monkeypatch, last_only):
    evidence, state, result = _prepare(monkeypatch, stop_after=1, last_only=last_only)
    assert state['points'] == 1
    assert evidence is None
    assert result.rematch_evidence is None


def test_cancel_before_preparation_does_no_point_work(monkeypatch):
    evidence, state, _ = _prepare(monkeypatch, cancel=lambda: True)
    assert evidence is None
    assert state['points'] == 0


def test_false_stop_check_preserves_complete_evidence_and_source(monkeypatch):
    baseline, first, result = _prepare(monkeypatch)
    observed, second, other = _prepare(monkeypatch, cancel=lambda: False)
    assert first['points'] == second['points'] == 49
    assert rematch.validate_evidence(observed, other)
    assert rematch.source_digest(result) == rematch.source_digest(other)
    assert baseline.keys() == observed.keys()
    for key in baseline:
        if isinstance(baseline[key], np.ndarray):
            np.testing.assert_array_equal(baseline[key], observed[key])
        else:
            assert baseline[key] == observed[key]


def test_real_engine_passes_stop_check_and_preserves_completed_numeric_fields(monkeypatch):
    rng = np.random.default_rng(735)
    image = cv2.GaussianBlur(rng.normal(size=(120, 120)).astype(np.float32), (0, 0), .6)
    params = DICParameters(subset_size=17, step_size=19, search_range=12,
                           subpixel_method='icgn', icgn_interp='bspline5', n_workers=1)
    outputs = []
    callbacks = []
    original = rematch.prepare_rematch_evidence
    def record(*args, **kwargs):
        callbacks.append(kwargs['is_cancelled'])
        return original(*args, **kwargs)
    monkeypatch.setattr(rematch, 'prepare_rematch_evidence', record)
    for check in (None, lambda: False):
        engine = DICEngine(params)
        try:
            engine.set_cancellation_check(check)
            engine.set_reference_image(image, (24, 24, 72, 72))
            outputs.append(engine.process_frame(image))
        finally:
            engine.close()
    assert callbacks[0] is None and callbacks[1]() is False
    assert all(result.rematch_evidence is not None for result in outputs)
    for name in rematch._SOURCE_FIELDS + ('exx', 'eyy', 'exy', 'inplane_jacobian'):
        np.testing.assert_array_equal(getattr(outputs[0], name), getattr(outputs[1], name))
    for name, before in outputs[0].rematch_evidence.items():
        after = outputs[1].rematch_evidence[name]
        if isinstance(before, np.ndarray):
            np.testing.assert_array_equal(before, after)
        else:
            assert before == after


class _CancellingEngine:
    instances = []
    on_process = None
    def __init__(self, params=None, **kwargs):
        self.closed = False
        self.check = None
        self.calls = 0
        self.__class__.instances.append(self)
    def set_cancellation_check(self, check):
        self.check = check
    def set_reference_image(self, *args, **kwargs):
        pass
    def process_frame(self, frame):
        self.calls += 1
        assert callable(self.check)
        assert not self.check()
        self.__class__.on_process()
        assert self.check()
        return _result()
    def close(self):
        self.closed = True


@pytest.fixture
def stopped_engine(monkeypatch):
    state = {'cancelled': False}
    _CancellingEngine.instances = []
    monkeypatch.setattr(_CancellingEngine, 'on_process', lambda: state.update(cancelled=True))
    return state, _CancellingEngine, lambda: state['cancelled']


def test_gpu_sequence_cpu_runner_discards_cancelled_frame(stopped_engine):
    _, factory, callback = stopped_engine
    sink, progress = [], []
    engine = factory()
    with pytest.raises(gpu_execution.GPUExecutionCancelledError):
        gpu_execution._run_complete_sequence(engine, np.zeros((90, 90)), None,
            lambda: [np.zeros((90, 90))]*2, 2, callback,
            lambda count, total: progress.append(count), result_sink=sink)
    assert sink == [] and progress == [0]
    assert engine.calls == 1


def test_gpu_auto_cpu_retry_discards_cancelled_frame(monkeypatch, stopped_engine):
    _, factory, callback = stopped_engine
    image = np.zeros((90, 90), np.uint8)
    params = DICParameters(extra={'gpu_execution': {
        'schema_version': 1, 'mode': 'auto', 'numerical_mode': 'fast',
        'fused_threads': 512, 'auto_min_point_frames': 0}})
    plan = gpu_execution.GPUExecutionPlan(requested_mode='auto', backend='gpu',
        reason='ready', reason_code='gpu_preflight_ready', frame_count=2,
        fused_threads=512, runtime_python='qualified-python')
    class FailedGPU:
        def set_reference_image(self, *args):
            raise RuntimeError('device unavailable')

        def close(self):
            pass
    with pytest.raises(gpu_execution.GPUExecutionCancelledError):
        gpu_execution.execute_frame_sequence(params, image, None, lambda: [image]*2,
            2, is_cancelled=callback, engine_factory=factory,
            gpu_engine_factory=lambda *args: FailedGPU(), prevalidated_plan=plan)
    assert factory.instances[0].closed and factory.instances[0].calls == 1


def test_batch_sequential_discards_cancelled_frame_and_closes(stopped_engine):
    from src.gui.batch_panel import _iter_cpu_batch_results
    _, factory, callback = stopped_engine
    image = np.zeros((90, 90), np.uint8)
    results = list(_iter_cpu_batch_results(image, None, DICParameters(), [image]*2,
        expected=2, start_at=0, job_start=0, job_step=1, source='input',
        is_cancelled=callback, budget=dict(frame_workers=1, subset_threads=1,
                                         memory_budget_bytes=1024**3), engine_factory=factory))
    assert results == []
    assert factory.instances[0].closed and factory.instances[0].calls == 1


def test_parallel_single_worker_discards_cancelled_frame_and_closes(monkeypatch, stopped_engine):
    _, factory, callback = stopped_engine
    monkeypatch.setattr(parallel_batch, 'DICEngine', factory)
    image = np.zeros((90, 90), np.uint8)
    results = list(parallel_batch.iter_chunk_results(image, None, DICParameters(), [image]*2,
                    n_procs=1, chunk=1, is_cancelled=callback, memory_budget_bytes=1024**3))
    assert results == []
    assert factory.instances[0].closed and factory.instances[0].calls == 1


def test_parallel_child_discards_whole_chunk_when_point_check_stops(monkeypatch, stopped_engine):
    _, factory, _ = stopped_engine
    event = multiprocessing.get_context().Event()
    monkeypatch.setattr(factory, 'on_process', event.set)
    monkeypatch.setattr(parallel_batch, 'DICEngine', factory)
    old = dict(parallel_batch._WORKER)
    try:
        parallel_batch._init_worker(np.zeros((90, 90)), None, DICParameters(), event)
        start, rows = parallel_batch._process_chunk((7, [np.zeros((90, 90))]*3))
        assert start == 7 and rows == []
        assert factory.instances[0].calls == 1
    finally:
        parallel_batch._WORKER.clear()
        parallel_batch._WORKER.update(old)


def test_analysis_thread_discards_cancelled_frame(monkeypatch, stopped_engine):
    from PySide6.QtWidgets import QApplication
    from src.gui import app_window
    app = QApplication.instance() or QApplication([])
    state, factory, callback = stopped_engine
    image = np.zeros((90, 90), np.uint8)
    class Loader:
        def total_frames(self):
            return 3

        def frames(self):
            return iter([image] * 3)
    loader = Loader()
    monkeypatch.setattr(app_window, 'DICEngine', factory)
    monkeypatch.setattr(parallel_batch, 'should_use_parallel', lambda *args, **kwargs: False)
    thread = app_window.AnalysisThread(loader, DICParameters())
    monkeypatch.setattr(factory, 'on_process', lambda: setattr(thread, '_running', False))
    done, errors = [], []
    thread.analysis_done.connect(lambda ok: done.append(ok))
    thread.error.connect(errors.append)
    thread.run()
    assert not errors
    assert done == [False] and thread.results == []
    assert factory.instances[0].closed and factory.instances[0].calls == 1
    app.processEvents()


def test_stage3_known_truth_cancellation_has_no_retained_result(monkeypatch, stopped_engine):
    from src.core import optimizer_stage3_known_truth as known
    _, factory, callback = stopped_engine
    image = np.zeros((90, 90), np.float32)
    case = SimpleNamespace(reference=image, deformed=image, roi=None)
    monkeypatch.setattr(known, '_verify_product_grid', lambda *args, **kwargs: None)
    retained = []
    with pytest.raises(known.Stage3KnownTruthCancelled):
        known._run_one_case(case=case, record_id='r', candidate_id='c', subset=17,
            mode='icgn_bspline5', step=10, search=12, engine_factory=factory,
            cancel_cb=callback, postprocess_grid=(), retained_result_cb=retained.append)
    assert retained == []
    assert factory.instances[0].closed


def _waiting_worker_init(ref, roi, params, event, done_counter, started, stopped):
    """Runs in a fresh child, using the product initializer's callback."""
    parallel_batch._init_worker(ref, roi, params, event, done_counter)
    engine = parallel_batch._WORKER['eng']
    def process(frame):
        if np.any(frame):
            started.set()
            limit = time.monotonic() + 8
            while not engine._backend._cancellation_check():
                if time.monotonic() > limit:
                    raise AssertionError('child did not receive cooperative stop')
                time.sleep(.01)
            stopped.set()
        return _result()
    engine.process_frame = process


@pytest.mark.parametrize('reason', ['cancel', 'close'])
def test_process_pool_cooperative_stop_and_reaps_children(monkeypatch, reason):
    """Exercise the actual spawn-safe Event and normal shutdown, no forced kill."""
    context = multiprocessing.get_context()
    from src.core import hardware
    # Exercise the two-worker route regardless of this PC's changing free RAM.
    # The 64 x 64 fixture itself is bounded; this is not a speed measurement.
    monkeypatch.setattr(hardware, 'available_memory_bytes', lambda: 8*1024**3)
    started, stopped = context.Event(), context.Event()
    previous = {child.pid for child in multiprocessing.active_children()}
    actual_executor = parallel_batch.ProcessPoolExecutor
    class Pool(actual_executor):
        terminate_workers = None
        def __init__(self, *, max_workers, initializer, initargs):
            assert initializer is parallel_batch._init_worker
            super().__init__(max_workers=max_workers, initializer=_waiting_worker_init,
                             initargs=(*initargs, started, stopped))
    monkeypatch.setattr(parallel_batch, 'ProcessPoolExecutor', Pool)
    zero = np.zeros((64, 64), np.uint8)
    frames = [np.ones_like(zero)]*2 if reason == 'cancel' else [zero, np.ones_like(zero)]
    callback = started.is_set if reason == 'cancel' else lambda: False
    stream = parallel_batch.iter_chunk_results(zero, None, DICParameters(), frames,
        n_procs=2, chunk=1, is_cancelled=callback, memory_budget_bytes=4*1024**3)
    if reason == 'cancel':
        assert list(stream) == []
    else:
        assert next(stream)[0] == 0
        assert started.wait(10), 'second worker did not start'
        stream.close()
    assert stopped.is_set()
    assert {child.pid for child in multiprocessing.active_children()} <= previous
