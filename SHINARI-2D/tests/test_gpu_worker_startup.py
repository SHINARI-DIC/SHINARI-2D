"""Startup deadlines and failure cleanup, without CUDA or a GPU runtime.

Virtual time checks the production 60/300 second limits. A standard-library
child then exercises the real pipes, reader thread and shared-memory ownership
with short initialization limits; it never imports the numeric worker.
"""

from __future__ import annotations

import io
import json
import queue
import sys
from multiprocessing import shared_memory
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gpu import provider as provider_module
from src.gpu import worker_client as worker_module
from src.gpu.device_lock import GPUDeviceLease


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INITIAL_RECORD = {
    "selected_backend": "cuda-fused",
    "selected_engine": "fused",
    "fused_qualified": True,
    "numerical_mode": "fast",
    "input_dtype": "float32",
    "image_edge_policy": "one_sided",
}


class _TimedReply:
    def __init__(self, *, delay, event="message", response_id=1):
        self.now = 0.0
        self.delay = delay
        self.event = event
        self.response_id = response_id
        self.waits = []

    def get(self, *, timeout):
        self.waits.append(timeout)
        self.now += timeout
        if self.now < self.delay:
            raise queue.Empty
        if self.event != "message":
            return self.event, EOFError("test child exited")
        return "message", {
            "protocol_version": worker_module.PROTOCOL_VERSION,
            "request_id": self.response_id,
            "ok": True,
            "result": {"completed": True},
        }


def _virtual_client(monkeypatch, reply):
    client = object.__new__(worker_module.ShinariGPUWorkerClient)
    client._closed = True  # The bare request fixture owns no process or buffers.
    client._process = SimpleNamespace(stdin=io.BytesIO(), poll=lambda: None)
    client._request_id = 0
    client._timeout_s = 60.0
    client._initialization_timeout_s = 300.0
    client._cancellation_check = None
    client._stderr_log_path = None
    client._response_queue = reply
    # Replace only this module's clock, not time.monotonic used by pytest/Qt.
    monkeypatch.setattr(worker_module, "time", SimpleNamespace(monotonic=lambda: reply.now))
    return client


def test_init_reply_after_75_seconds_uses_the_preparation_deadline(monkeypatch):
    reply = _TimedReply(delay=75.0)
    client = _virtual_client(monkeypatch, reply)
    assert client._request("init", {}) == {"completed": True}
    assert reply.now == pytest.approx(75.0, abs=0.1)
    assert max(reply.waits) <= 0.1


@pytest.mark.parametrize("command", [
    "handshake", "match", "match_stateful", "update_stateful", "reset", "close",
])
def test_ordinary_requests_still_time_out_at_60_seconds(monkeypatch, command):
    reply = _TimedReply(delay=75.0)
    client = _virtual_client(monkeypatch, reply)
    with pytest.raises(worker_module.GPUWorkerProtocolError, match=f"after 60s during {command}"):
        client._request(command, {})
    assert reply.now == pytest.approx(60.0)
    assert max(reply.waits) <= 0.1


def test_unresponsive_init_has_a_finite_300_second_deadline(monkeypatch):
    reply = _TimedReply(delay=301.0)
    client = _virtual_client(monkeypatch, reply)
    with pytest.raises(worker_module.GPUWorkerProtocolError, match="after 300s during init"):
        client._request("init", {})
    assert reply.now == pytest.approx(300.0)
    assert max(reply.waits) <= 0.1


@pytest.mark.parametrize("failure", ["cancel", "callback_error", "eof", "wrong_id"])
def test_long_init_wait_still_rejects_cancellation_and_bad_replies(monkeypatch, failure):
    reply = _TimedReply(
        delay=75.0 if failure in ("cancel", "callback_error") else 0.3,
        event="eof" if failure == "eof" else "message",
        response_id=999 if failure == "wrong_id" else 1,
    )
    client = _virtual_client(monkeypatch, reply)
    if failure in ("cancel", "callback_error"):
        def cancellation_check():
            if reply.now < 0.25:
                return False
            if failure == "callback_error":
                raise RuntimeError("product cancellation callback failed")
            return True

        client._cancellation_check = cancellation_check
        exception, message = worker_module.GPUWorkerCancelledError, "cancelled"
    else:
        exception = worker_module.GPUWorkerProtocolError
        message = "control pipe" if failure == "eof" else "id mismatch"
    with pytest.raises(exception, match=message):
        client._request("init", {})
    assert reply.now <= 0.4


def _inputs():
    return np.zeros((24, 24), dtype=np.float32), np.array([[12.0, 12.0]])


def _params():
    return provider_module.DICParameters(subset_size=9, search_range=1,
                                         subpixel_method="parabola")


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("entry", ["client", "provider", "factory"])
def test_invalid_initialization_limit_is_rejected_before_resources(monkeypatch, value, entry):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid initialization limit reached worker/lease creation")

    monkeypatch.setattr(worker_module.ShinariGPUWorkerClient, "_start_worker", forbidden)
    if entry == "client":
        reference, centers = _inputs()
        call = lambda: worker_module.ShinariGPUWorkerClient(
            reference, centers, subset_size=9, search_range=1,
            initialization_timeout_s=value,
        )
    else:
        kwargs = dict(frame_count=1, initialization_timeout_s=value,
                      device_lease_factory=forbidden, worker_client_factory=forbidden)
        call = (lambda: provider_module.Shinari2DZNCCProvider(**kwargs)) if entry == "provider" else (
            lambda: provider_module.create_accelerated_engine(_params(), **kwargs)
        )
    with pytest.raises(ValueError, match="initialization_timeout_s"):
        call()


@pytest.mark.parametrize("initialization_limit", [None, 19.0])
def test_engine_factory_and_provider_forward_the_separate_limit(tmp_path, initialization_limit):
    calls = []

    class Client:
        execution_record = INITIAL_RECORD

        def __init__(self, *args, **kwargs):
            calls.append(kwargs)

        def close(self):
            pass

    options = {} if initialization_limit is None else {"initialization_timeout_s": initialization_limit}
    engine = provider_module.create_accelerated_engine(
        _params(), frame_count=1, timeout_s=7.0,
        device_lock_path=str(tmp_path / "device.lock"), worker_client_factory=Client,
        **options,
    )
    try:
        provider_module.provider_for_engine(engine).initialize(*_inputs(), _params())
        assert len(calls) == 1
        assert calls[0]["timeout_s"] == 7.0
        assert calls[0]["initialization_timeout_s"] == (300.0 if initialization_limit is None else 19.0)
    finally:
        engine.close()


# Deliberately self-contained: no product imports, NumPy, CUDA, or installed GPU
# runtime. The framing/fields are the existing protocol, with no timeout field.
_CHILD_SOURCE = r'''
import json
import struct
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path

identity, record = json.loads(sys.argv[1]), json.loads(sys.argv[2])
action, target_init = sys.argv[3], int(sys.argv[4])
marker = Path(sys.argv[5])
buffers = []
init_count = 0

def read_exact(size):
    chunks = bytearray()
    while len(chunks) < size:
        part = sys.stdin.buffer.read(size - len(chunks))
        if not part:
            raise EOFError()
        chunks.extend(part)
    return bytes(chunks)

def close_buffers():
    while buffers:
        buffers.pop().close()

try:
    while True:
        request = json.loads(read_exact(struct.unpack('>I', read_exact(4))[0]))
        assert request['protocol_version'] == 'shinari-gpu-zncc-ipc/3'
        assert 'initialization_timeout_s' not in request
        command = request['command']
        if command == 'handshake':
            result = {'runtime_identity': identity, 'capability': {'available': True}}
        elif command == 'init':
            init_count += 1
            for descriptor in request['shared_memory'].values():
                try:
                    buffer = shared_memory.SharedMemory(name=descriptor['name'], track=False)
                except TypeError:  # Python before 3.13.
                    buffer = shared_memory.SharedMemory(name=descriptor['name'])
                buffers.append(buffer)
            if init_count == target_init:
                marker.write_text('attached', encoding='utf-8')
                if action == 'exit':
                    sys.exit(17)
                if action in ('timeout', 'cancel'):
                    time.sleep(30)
            result = {'execution_record': dict(record, test_init_count=init_count)}
        elif command == 'reset':
            close_buffers()
            result = {'reset': True}
        elif command == 'close':
            close_buffers()
            result = {'closed': True}
        else:
            raise AssertionError(command)
        payload = json.dumps({'protocol_version': request['protocol_version'],
            'request_id': request['request_id'], 'ok': True, 'result': result}).encode()
        sys.stdout.buffer.write(struct.pack('>I', len(payload)) + payload)
        sys.stdout.buffer.flush()
        if command == 'close':
            break
except EOFError:
    pass
finally:
    close_buffers()
'''


@pytest.fixture
def child_worker(monkeypatch, tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(_CHILD_SOURCE, encoding="utf-8")
    identity = worker_module._load_expected_runtime_identity(PROJECT_ROOT)
    original_popen = worker_module.subprocess.Popen
    clients, processes = [], []
    scenario = SimpleNamespace(action="none", target_init=99, marker=tmp_path / "init.txt")

    class RecordingClient(worker_module.ShinariGPUWorkerClient):
        def __new__(cls, *args, **kwargs):
            client = super().__new__(cls)
            clients.append(client)
            return client

    def launch(arguments, **kwargs):
        assert arguments[-3:] == ["-u", "-m", "shinari_gpu_zncc.worker"]
        process = original_popen([
            sys.executable, "-I", "-u", str(script), json.dumps(identity),
            json.dumps(INITIAL_RECORD), scenario.action, str(scenario.target_init),
            str(scenario.marker),
        ], **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(worker_module.subprocess, "Popen", launch)
    monkeypatch.setattr(worker_module.ShinariGPUWorkerClient, "_runtime_python", lambda self: Path(sys.executable))
    monkeypatch.setattr(worker_module.ShinariGPUWorkerClient, "_worker_log_directory", staticmethod(lambda: tmp_path / "logs"))
    scenario.client_type = RecordingClient
    scenario.clients = clients
    scenario.processes = processes
    scenario.options = dict(
        subset_size=9, search_range=1, project_root=str(PROJECT_ROOT),
        timeout_s=5.0, initialization_timeout_s=0.3,
        cancellation_check=lambda: scenario.action == "cancel" and scenario.marker.exists(),
    )
    yield scenario
    # A failed assertion must not leave the test's own sleeping child behind.
    for client in clients:
        client._abort_and_cleanup()
        client._closed = True
        if client._reader_thread is not None:
            client._reader_thread.join(timeout=2.0)


def _assert_resources_released(client, processes):
    assert len(processes) == 1
    assert client._process is processes[0]
    assert processes[0].poll() is not None
    assert processes[0].stdin.closed
    assert processes[0].stdout.closed
    client._reader_thread.join(timeout=2.0)
    assert not client._reader_thread.is_alive()
    assert client._stderr_handle is None
    assert client._owned_shm == {}
    assert client._current_view is None
    assert client._output_view is None
    assert client.shared_memory_names
    for name in client.shared_memory_names:
        try:
            unexpected = shared_memory.SharedMemory(name=name)
        except FileNotFoundError:
            continue
        unexpected.close()
        pytest.fail(f"shared memory survived worker cleanup: {name}")


@pytest.mark.parametrize("phase", ["constructor", "reinitialize"])
@pytest.mark.parametrize("action", ["timeout", "cancel", "exit"])
def test_real_child_init_failure_cleans_process_reader_and_shared_memory(child_worker, phase, action):
    child_worker.action = action
    child_worker.target_init = 1 if phase == "constructor" else 2
    exception = worker_module.GPUWorkerCancelledError if action == "cancel" else worker_module.GPUWorkerProtocolError
    message = {"timeout": "after 0.3s during init", "cancel": "cancelled", "exit": "control pipe"}[action]
    if phase == "reinitialize":
        client = child_worker.client_type(*_inputs(), **child_worker.options)
        assert client.execution_record["test_init_count"] == 1
    with pytest.raises(exception, match=message):
        if phase == "constructor":
            child_worker.client_type(*_inputs(), **child_worker.options)
        else:
            client.reinitialize(*_inputs(), subset_size=9, search_range=1)
    client = child_worker.clients[-1]
    assert child_worker.marker.read_text(encoding="utf-8") == "attached"
    assert len(client.shared_memory_names) == (4 if phase == "constructor" else 8)
    _assert_resources_released(client, child_worker.processes)
    if phase == "reinitialize":
        with pytest.raises(exception, match="unusable after an earlier failure"):
            client.reinitialize(*_inputs(), subset_size=9, search_range=1)


@pytest.mark.parametrize("action", ["timeout", "cancel", "exit"])
def test_real_child_initialization_failure_releases_provider_device_lease(child_worker, tmp_path, action):
    child_worker.action, child_worker.target_init = action, 1
    leases = []

    def lease_factory(path):
        lease = GPUDeviceLease(path)
        leases.append(lease)
        return lease

    lock_path = tmp_path / "device.lock"
    provider = provider_module.Shinari2DZNCCProvider(
        frame_count=1, project_root=str(PROJECT_ROOT), timeout_s=5.0,
        initialization_timeout_s=0.3, device_lock_path=str(lock_path),
        device_lease_factory=lease_factory, worker_client_factory=child_worker.client_type,
        cancellation_check=child_worker.options["cancellation_check"],
    )
    exception = worker_module.GPUWorkerCancelledError if action == "cancel" else worker_module.GPUWorkerProtocolError
    with pytest.raises(exception):
        provider.initialize(*_inputs(), _params())
    assert child_worker.marker.exists()
    assert len(leases) == 1
    assert leases[0]._handle is None
    assert provider._gpu_client is None
    assert provider._device_lease is None
    _assert_resources_released(child_worker.clients[-1], child_worker.processes)
    with GPUDeviceLease(lock_path):
        pass  # The OS lock is available again, not merely cleared on the provider.


def test_existing_worker_protocol_can_initialize_reinitialize_and_close(child_worker):
    options = {key: value for key, value in child_worker.options.items()
               if key != "initialization_timeout_s"}
    client = child_worker.client_type(*_inputs(), **options)
    assert client._initialization_timeout_s == 300.0
    assert client.execution_record["test_init_count"] == 1
    assert client.reinitialize(*_inputs(), subset_size=9, search_range=1)["test_init_count"] == 2
    assert len(child_worker.processes) == 1
    client.close()
    assert client._closed
    _assert_resources_released(client, child_worker.processes)
