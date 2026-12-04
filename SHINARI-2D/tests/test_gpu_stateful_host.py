"""Host routing and state ownership only; these tests do not qualify CUDA."""
from dataclasses import fields
import copy
import threading

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend
from src.gpu.worker_client import (
    GPUWorkerCancelledError, GPUWorkerProtocolError, ShinariGPUWorkerClient,
)
from src.gpu_worker.shinari_gpu_zncc import stateful_protocol as protocol


def _bits(a, b):
    if isinstance(a, np.ndarray):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert a.tobytes() == b.tobytes()
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _bits(x, y)
    else:
        assert a is None and b is None


class _RowsProvider:
    supports_icgn = True
    supports_stateful = True

    def initialize(self, reference, centers, params, *, stateful_state):
        self.params = params
        self.n = len(centers)
        self.state = copy.deepcopy(stateful_state)
        protocol.validate_state_arrays(self.state, self.n, params.subset_size)
        self.epoch = self.frame = 0
        self.pending = False
        self.events = []
        self.fail_update = False

    def match_stateful(self, current, *, state, frame_index, state_epoch):
        assert not self.pending
        assert (frame_index, state_epoch) == (self.frame, self.epoch)
        protocol.validate_state_arrays(state, self.n, self.params.subset_size)
        for key in protocol.ARRAY_KEYS:
            if key not in ('search_centers', 'update_mask'):
                _bits(state[key], self.state[key])
        self.pending = True
        self.events.append(('match', frame_index, state_epoch))
        rows = self.rows.copy()
        rows[state['active'] == 0, 1] = 0
        return rows

    def update_stateful(self, *, state, frame_index, from_epoch, to_epoch):
        assert self.pending and frame_index == self.frame
        assert (from_epoch, to_epoch) == (self.epoch, self.epoch + 1)
        protocol.validate_state_arrays(state, self.n, self.params.subset_size)
        np.testing.assert_array_equal(state['template_epochs'],
            self.state['template_epochs'] + state['update_mask'])
        assert not np.any((self.state['lost'] == 1) & (state['lost'] == 0))
        if self.fail_update:
            raise GPUWorkerProtocolError('update ACK rejected')
        self.state = copy.deepcopy(state)
        self.events.append(('ack', frame_index, to_epoch))
        self.epoch = to_epoch
        self.frame += 1
        self.pending = False

    def close(self):
        pass


CONDITIONS = [
    (mode, gmc, spm, interp)
    for mode, gmc in [('adaptive', False), ('sequential', False), ('fixed', True),
                      ('adaptive', True), ('sequential', True)]
    for spm, interp in [('parabola', 'bspline5'), ('gaussian', 'bspline5'),
                        ('icgn', 'bspline3'), ('icgn', 'bspline5')]
    if mode != 'sequential' or spm == 'icgn'
] + [('fixed', False, 'icgn', 'bspline3'), ('fixed', False, 'icgn', 'bspline5')]


@pytest.mark.parametrize('mode,gmc,spm,interp', CONDITIONS)
def test_stateful_route_stores_cpu_matches_and_acknowledges_reference_state(
    monkeypatch, mode, gmc, spm, interp,
):
    """Capture real CPU point results, then prohibit CPU point matching on GPU route."""
    reference = cv2.GaussianBlur(np.random.default_rng(21).normal(
        120, 22, (80, 80)).astype(np.float32), (0, 0), .8)
    params = DICParameters(subset_size=15, step_size=25, search_range=5,
        n_workers=1, subpixel_method=spm, icgn_interp=interp,
        icgn_fallback='parabola' if mode == 'fixed' and not gmc else 'nan',
        update_reference=mode == 'sequential', adaptive_reference=mode == 'adaptive',
        global_motion_comp=gmc, adaptive_update_threshold=.99999,
        adaptive_min_correlation=.5, extra={'intensity_mode': 'native'})
    provider = _RowsProvider()
    cpu = DICEngine(copy.deepcopy(params))
    via = DICEngine(copy.deepcopy(params), zncc_provider=provider)
    captured = []
    original_apply = OpenCVBackend._apply_adaptive_matches
    original_point = OpenCVBackend._tplmatch_one

    def capture_apply(self, results, *args):
        if self is cpu._backend:
            captured.extend(results)
        return original_apply(self, results, *args)

    def capture_point(*args, **kwargs):
        row = original_point(*args, **kwargs)
        if row is not None:
            captured.append(row)
        return row

    def forbidden(*args, **kwargs):
        raise AssertionError('stateful GPU route executed CPU point matching')

    try:
        for engine in (cpu, via):
            engine.set_reference_image(reference, (12, 12, 56, 56))
        for frame_index, (dx, dy) in enumerate(((.25, -.2), (.8, .1), (1.3, .4))):
            image = cv2.warpAffine(reference, np.float32([[1, 0, dx], [0, 1, dy]]),
                (80, 80), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            captured.clear()
            with monkeypatch.context() as m:
                m.setattr(OpenCVBackend, '_apply_adaptive_matches', capture_apply)
                m.setattr(OpenCVBackend, '_tplmatch_one', staticmethod(capture_point))
                expected = cpu.process_frame(image)
            rows = np.zeros((provider.n, 14), dtype=np.float64)
            rows[:, 0] = np.arange(provider.n)
            rows[:, 2:12] = np.nan
            for out in captured:
                if mode == 'adaptive':
                    i, match = out
                    if match is not None:
                        rows[i, 1] = 1
                        rows[i, 2:6] = match
                else:
                    i, u, v, x, y, score = out
                    rows[i, 1] = 1
                    rows[i, 2:5] = x, y, score
                    rows[i, 6:8] = u, v
            provider.rows = rows
            with monkeypatch.context() as m:
                m.setattr(via._backend, '_match_adaptive', forbidden)
                m.setattr(OpenCVBackend, '_tplmatch_one', staticmethod(forbidden))
                actual = via.process_frame(image)
            for field in fields(expected):
                a = getattr(expected, field.name)
                if isinstance(a, np.ndarray) or a is None:
                    _bits(a, getattr(actual, field.name))
            for key in ('_ref', '_poi', '_a_pos', '_a_tmpl', '_a_template_offset',
                        '_a_fail', '_a_lost', '_a_peak_self', '_sequential_lost',
                        '_gm_material_coordinates'):
                _bits(getattr(cpu._backend, key), getattr(via._backend, key))
            assert via._backend._gpu_state_epoch == frame_index + 1
            assert provider.events[-2:] == [('match', frame_index, frame_index),
                                           ('ack', frame_index, frame_index + 1)]
            for name in ('affine_dudx', 'affine_dudy', 'affine_dvdx', 'affine_dvdy'):
                assert getattr(actual, name) is None
    finally:
        cpu.close()
        via.close()


def _one_point():
    image = np.random.default_rng(4).normal(100, 20, (64, 64)).astype(np.float32)
    provider = _RowsProvider()
    params = DICParameters(subset_size=15, step_size=20, search_range=5,
        adaptive_reference=True, adaptive_update_threshold=.8,
        adaptive_min_correlation=.5, adaptive_max_fail=2,
        subpixel_method='icgn', n_workers=1, extra={'intensity_mode': 'native'})
    engine = DICEngine(params, zncc_provider=provider)
    engine.set_reference_image(image, (24, 24, 15, 15))
    provider.rows = np.zeros((1, 14), np.float64)
    provider.rows[0, 1:6] = (1, 31.25, 30.75, .95, .6)
    return image, provider, engine


def test_adaptive_translation_update_low_quality_lost_and_ack_failure():
    image, provider, engine = _one_point()
    try:
        engine.process_frame(image)
        np.testing.assert_array_equal(engine._backend._gpu_last_update_mask, [1])
        np.testing.assert_array_equal(engine._backend._gpu_template_epochs, [1])
        np.testing.assert_array_equal(engine._backend._a_template_offset, [[.25, -.25]])
        provider.rows[0, 4:6] = .3
        held = engine.process_frame(image)
        assert np.isfinite(held.displacements).all()
        assert engine._backend._a_fail.item() == 1
        assert not engine._backend._a_lost.item()
        lost = engine.process_frame(image)
        assert np.isnan(lost.displacements).all() and lost.correlation.item() == 0
        assert engine._backend._a_lost.item()
        assert provider.state['active'].item() == 0
        provider.fail_update = True
        with pytest.raises(GPUWorkerProtocolError, match='ACK'):
            engine.process_frame(image)
        # A failed acknowledgement must not mark this frame complete.
        assert engine._backend._gpu_frame_index == 3
        assert engine._backend._gpu_state_epoch == 3
    finally:
        engine.close()


def _client_stub():
    image, provider, engine = _one_point()
    state = provider.state
    engine.close()
    client = object.__new__(ShinariGPUWorkerClient)
    client._closed = client._poisoned = False
    client._stateful_metadata = dict(schema_version=1, session_id='test', signature='a'*64)
    client._subset_count = 1
    client._stateful_subset_size = 15
    client._state_views = copy.deepcopy(state)
    client._current_view = np.empty_like(image)
    client._output_view = np.zeros((1, 14), np.float64)
    client._reference_shape = image.shape
    client._reference_dtype = image.dtype
    client._call_lock = threading.Lock()
    client._execution_record = {}
    client._abort_and_cleanup = lambda: None
    return client, state, image


@pytest.mark.parametrize('failure', ['wrong_epoch', 'wrong_hash', 'cancel'])
def test_client_rejects_wrong_ack_and_keeps_cancellation_type(failure):
    client, state, image = _client_stub()
    def request(command, body):
        if failure == 'cancel':
            raise GPUWorkerCancelledError('cancel')
        ack = protocol.state_ack(body['stateful'], client._state_views)
        if failure == 'wrong_epoch':
            ack['state_epoch'] += 1
        else:
            ack['payload_sha256'] = '0'*64
        return {'stateful_ack': ack, 'row_count': 1, 'execution_record': {}}
    client._request = request
    error = GPUWorkerCancelledError if failure == 'cancel' else GPUWorkerProtocolError
    with pytest.raises(error):
        client.match_stateful(image, state=state, frame_index=0, state_epoch=0)
    assert client._poisoned


def test_bad_input_is_not_reclassified_as_a_gpu_failure():
    client, state, image = _client_stub()
    client._request = lambda *args: pytest.fail('invalid input was sent to worker')
    state['point_ids'] = np.array([2], dtype=np.int64)
    with pytest.raises(ValueError, match='point IDs'):
        client.match_stateful(image, state=state, frame_index=0, state_epoch=0)
    assert not client._poisoned


def test_product_provider_transmits_state_and_rejects_mutated_settings(monkeypatch):
    from src.gpu import provider as module
    from src.gpu.provider import Shinari2DIntegrationError
    calls = []

    class Lease:
        def __init__(self, path):
            pass
        def acquire(self):
            pass
        def close(self):
            pass

    class Client:
        def __init__(self, reference, centers, **kwargs):
            self.metadata = kwargs['stateful']['metadata']
            self.state = copy.deepcopy(kwargs['stateful']['arrays'])
            self.n = len(centers)
            assert kwargs['icgn']['seed_retry'] is False
            assert kwargs['icgn']['candidate_switch'] is False
            self.execution_record = dict(selected_backend='cuda-fused',
                selected_engine='fused', fused_qualified=True, numerical_mode='fast',
                input_dtype='float32', image_edge_policy='one_sided',
                last_actual_device='cuda:0', last_algorithm='cupy-fused-shared',
                last_cpu_verified_subsets=0, session_failed=False,
                last_subpixel_method='icgn',
                icgn={'interpolation': 'bspline5', 'actual_device': 'cuda:0'},
                stateful={**self.metadata})

        def match_stateful(self, image, *, state, frame_index, state_epoch):
            calls.append(('match', frame_index, state_epoch))
            rows = np.zeros((self.n, 14), np.float64)
            rows[:, 0] = np.arange(self.n)
            rows[:, 1] = 1
            rows[:, 2:4] = state['reference_centers']
            rows[:, 4:6] = 1
            return rows, copy.deepcopy(self.execution_record)

        def update_stateful(self, *, state, frame_index, from_epoch, to_epoch):
            calls.append(('ack', frame_index, to_epoch))
            self.state = copy.deepcopy(state)
            self.execution_record['stateful'].update(frame_index=frame_index+1, state_epoch=to_epoch)
            return copy.deepcopy(self.execution_record)

        def close(self):
            pass

    params = DICParameters(subset_size=15, step_size=20, search_range=5,
        adaptive_reference=True, subpixel_method='icgn', icgn_interp='bspline5',
        icgn_seed_retry=True, n_workers=1, extra={'intensity_mode': 'native'})
    provider = module.Shinari2DZNCCProvider(frame_count=3,
        device_lease_factory=Lease, worker_client_factory=Client)
    engine = DICEngine(params, zncc_provider=provider)
    image = np.random.default_rng(11).normal(100, 20, (64, 64)).astype(np.float32)
    try:
        engine.set_reference_image(image, (24, 24, 15, 15))
        module._register_provider(engine, provider)
        results = module.process_frames_pipelined(engine, [image, image])
        assert len(results) == 2
        assert calls == [('match', 0, 0), ('ack', 0, 1), ('match', 1, 1), ('ack', 1, 2)]
        with pytest.raises(ValueError, match='cannot prefetch'):
            provider.prefetch_frame(image)
        params.adaptive_update_threshold -= .01
        with pytest.raises(Shinari2DIntegrationError, match='parameters changed'):
            engine.process_frame(image)
        assert len(calls) == 4
    finally:
        engine.close()


@pytest.mark.parametrize('sequential', [False, True])
def test_icgn_parabola_fallback_keeps_cpu_scalar_rounding(monkeypatch, sequential):
    reference = cv2.GaussianBlur(np.random.default_rng(2).normal(
        100, 20, (64, 64)).astype(np.float32), (0, 0), .8)
    params = DICParameters(subset_size=15, step_size=20, search_range=5,
        subpixel_method='icgn', icgn_fallback='parabola', update_reference=sequential,
        icgn_seed_retry=True, n_workers=1, extra={'intensity_mode': 'native'})
    provider = _RowsProvider()
    cpu = DICEngine(copy.deepcopy(params))
    via = DICEngine(copy.deepcopy(params), zncc_provider=provider)
    original_point = OpenCVBackend._tplmatch_one
    captured = []
    def capture(*args, **kwargs):
        row = original_point(*args, **kwargs)
        captured.append(row)
        return row
    monkeypatch.setattr(OpenCVBackend, '_icgn_refine', staticmethod(
        lambda *a, **kw: (0., 0., 0., 0., 0., 0., 0., False)))
    try:
        for e in (cpu, via):
            e.set_reference_image(reference, (24, 24, 15, 15))
        for dx in (.3, .65):
            image = cv2.warpAffine(reference, np.float32([[1, 0, dx], [0, 1, -.2]]),
                (64, 64), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            captured.clear()
            with monkeypatch.context() as m:
                m.setattr(OpenCVBackend, '_tplmatch_one', staticmethod(capture))
                expected = cpu.process_frame(image)
            provider.rows = np.zeros((1, 14), np.float64)
            i, u, v, x, y, score = captured[0]
            provider.rows[0, 1:8] = (1, x, y, score, score, u, v)
            provider.rows[0, 12] = 6  # rejected IC-GN, finite parabola fallback
            with monkeypatch.context() as m:
                m.setattr(OpenCVBackend, '_tplmatch_one', staticmethod(
                    lambda *a, **kw: pytest.fail('GPU route called CPU point matcher')))
                actual = via.process_frame(image)
            _bits(expected.displacements, actual.displacements)
            _bits(expected.correlation, actual.correlation)
            _bits(cpu._backend._poi, via._backend._poi)
            assert actual.affine_dudx is None
    finally:
        cpu.close()
        via.close()


def test_provider_bad_current_is_a_sequence_data_error_without_cpu_retry(monkeypatch):
    from src.core import gpu_execution as ge
    from src.gpu.provider import Shinari2DZNCCProvider
    params = DICParameters(adaptive_reference=True, extra={
        'gpu_execution': {'schema_version': 1, 'mode': 'auto', 'auto_min_point_frames': 0}})
    provider = object.__new__(Shinari2DZNCCProvider)
    provider._reference_shape = (64, 64)
    provider._reference_dtype = np.dtype('float32')
    provider._require_ready = lambda: (None, params)
    class Engine:
        closed = False
        execution_record = {}
        def set_reference_image(self, *a, **kw):
            pass
        def process_frame(self, image):
            return provider.match_stateful(np.zeros((2, 2), np.float32),
                state={}, frame_index=0, state_epoch=0)
        def close(self):
            self.closed = True
    engine = Engine()
    monkeypatch.setattr(ge, 'plan_gpu_execution', lambda *a, **kw:
        ge.GPUExecutionPlan('auto', 'gpu', 'test', frame_count=1))
    with pytest.raises(ge.GPUSequenceDataError) as caught:
        ge.execute_frame_sequence(params, np.zeros((64, 64), np.float32), None,
            lambda: iter([np.zeros((64, 64), np.float32)]), 1,
            gpu_engine_factory=lambda *a: engine,
            engine_factory=lambda *a, **kw: pytest.fail('invalid input triggered CPU retry'))
    assert engine.closed
    assert caught.value.execution_meta['cpu_fallback'] is False
    assert caught.value.execution_meta['data_failure_type'] == 'GPUSequenceDataError'


def test_client_passes_nonfinite_values_to_roi_aware_worker_validation():
    reference = np.zeros((16, 16), np.float32)
    reference[0, 0], reference[0, 1] = np.nan, np.inf
    prepared, centers = ShinariGPUWorkerClient._validate_init_inputs(reference,
        np.array([[8., 8.]], np.float64))
    assert np.isnan(prepared[0, 0]) and np.isposinf(prepared[0, 1])
    np.testing.assert_array_equal(centers, [[8., 8.]])


@pytest.mark.parametrize('mode,failure', [
    ('auto', 'protocol'), ('required', 'protocol'), ('auto', 'cancel'),
])
def test_stateful_late_ack_failure_uses_whole_sequence_policy(monkeypatch, mode, failure):
    """A failed state commit cannot publish a prefix or reuse its CPU state."""
    from src.core import gpu_execution as ge

    image = cv2.GaussianBlur(np.random.default_rng(37).normal(
        100, 20, (64, 64)).astype(np.float32), (0, 0), .8)
    images = [cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, .1]]),
        (64, 64), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        for dx in (.2, .5, .8)]
    roi = (24, 24, 15, 15)
    params = DICParameters(subset_size=15, step_size=20, search_range=5,
        adaptive_reference=True, subpixel_method='parabola', n_workers=1,
        extra={'intensity_mode': 'native', 'gpu_execution': {
            'schema_version': 1, 'mode': mode, 'auto_min_point_frames': 0}})
    expected_engine = DICEngine(copy.deepcopy(params))
    try:
        expected_engine.set_reference_image(image, roi)
        expected = [expected_engine.process_frame(frame) for frame in images]
    finally:
        expected_engine.close()

    class FailingCommitProvider(_RowsProvider):
        closed = False

        def initialize(self, *args, **kwargs):
            super().initialize(*args, **kwargs)
            self.rows = np.zeros((self.n, 14), np.float64)
            self.rows[:, 0] = np.arange(self.n)
            self.rows[:, 1:6] = (1, 33., 31., .95, .6)

        def update_stateful(self, **kwargs):
            if kwargs['frame_index'] == 1:
                error = (GPUWorkerCancelledError if failure == 'cancel'
                         else GPUWorkerProtocolError)
                raise error('injected late update ACK failure')
            return super().update_stateful(**kwargs)

        def close(self):
            self.closed = True

    provider = FailingCommitProvider()
    gpu_engine = DICEngine(copy.deepcopy(params), zncc_provider=provider)
    cpu_engines = []
    frame_starts = []

    def frames_factory():
        frame_starts.append(len(frame_starts))
        return iter(images)

    def cpu_factory(cpu_params):
        assert provider.closed
        engine = DICEngine(cpu_params)
        cpu_engines.append(engine)
        return engine

    monkeypatch.setattr(ge, 'plan_gpu_execution', lambda *a, **kw:
        ge.GPUExecutionPlan(mode, 'gpu', 'test', frame_count=len(images)))
    if mode == 'auto' and failure == 'protocol':
        outcome = ge.execute_frame_sequence(params, image, roi, frames_factory,
            len(images), gpu_engine_factory=lambda *a: gpu_engine,
            engine_factory=cpu_factory)
        assert len(cpu_engines) == 1 and len(frame_starts) == 2
        assert outcome.execution_meta['discarded_gpu_frames'] == 1
        assert outcome.execution_meta['actual_backend'] == 'cpu'
        assert outcome.execution_meta['cpu_fallback'] is True
        assert outcome.execution_meta['completed'] is True
        assert len(outcome.results) == len(expected)
        for actual, control in zip(outcome.results, expected):
            for field in fields(control):
                value = getattr(control, field.name)
                if isinstance(value, np.ndarray) or value is None:
                    _bits(value, getattr(actual, field.name))
    else:
        error = (ge.GPUExecutionCancelledError if failure == 'cancel'
                 else ge.GPUExecutionError)
        with pytest.raises(error):
            ge.execute_frame_sequence(params, image, roi, frames_factory,
                len(images), gpu_engine_factory=lambda *a: gpu_engine,
                engine_factory=cpu_factory)
        assert not cpu_engines and len(frame_starts) == 1
    assert provider.closed
    assert gpu_engine._backend._gpu_frame_index == 1
    assert gpu_engine._backend._gpu_state_epoch == 1
