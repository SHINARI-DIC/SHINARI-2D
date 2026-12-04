"""CPU-only failure-code/identity/protocol contracts; no worker process or CUDA."""
import io
from pathlib import Path
import queue
import re
from types import SimpleNamespace
import pytest
from src.gpu import worker_client as wc
from src.gpu_worker.shinari_gpu_zncc import identity,worker
from src.gpu_worker.shinari_gpu_zncc.errors import UnsupportedWorkloadError,ZNCCCapacityError,ZNCCExecutionError,failure_code


def test_worker_errors_carry_code_and_detail():
    e=UnsupportedWorkloadError('x',code='low_texture_frame',detail={'a':1})
    assert str(e)=='x' and e.code=='low_texture_frame' and e.detail=={'a':1}
    e=ZNCCCapacityError('y')
    assert e.code=='' and e.detail=={}


def test_failure_code_follows_causes():
    class OutOfMemoryError(MemoryError): pass
    try:
        try: raise OutOfMemoryError('memory')
        except OutOfMemoryError as cause: raise ZNCCExecutionError('z') from cause
    except ZNCCExecutionError as e:
        assert failure_code(e)=='out_of_memory'
    assert failure_code(UnsupportedWorkloadError('x',code='low_texture_frame'))=='low_texture_frame'
    assert failure_code(ValueError('v'))==''


def test_worker_failure_response_has_code_and_detail():
    result=worker._failure(7,'execution',UnsupportedWorkloadError('m',code='low_texture_frame'))
    assert result['error']=={'kind':'execution','type':'UnsupportedWorkloadError','message':'m','code':'low_texture_frame','detail':{}}
    assert result['protocol_version']=='shinari-gpu-zncc-ipc/3'


def test_client_exception_keeps_worker_error_fields():
    client=object.__new__(wc.ShinariGPUWorkerClient)
    client._process=SimpleNamespace(stdin=io.BytesIO(),poll=lambda:None)
    client._request_id=6
    client._response_queue=queue.Queue()
    client._timeout_s=60.
    client._stderr_log_path=None
    client._cancellation_check=None
    client._response_queue.put(('message',worker._failure(7,'execution',UnsupportedWorkloadError('m',code='low_texture_frame'))))
    with pytest.raises(wc.GPUWorkerExecutionError) as caught:
        client._request('match',{})
    e=caught.value
    assert e.worker_error_type=='UnsupportedWorkloadError'
    assert e.worker_error_code=='low_texture_frame'
    assert e.worker_error_detail=={}
    assert 'UnsupportedWorkloadError: m' in str(e)


def test_client_exception_defaults():
    for e in (wc.GPUWorkerProtocolError('p'),wc.GPUWorkerRuntimeMismatchError('q')):
        assert e.worker_error_type=='' and e.worker_error_code=='' and e.worker_error_detail=={}


def test_identity_and_protocol_values():
    assert identity.PACKAGE_VERSION=='0.14.6'
    assert identity.QUALIFICATION_ID=='shinari-zncc-reference-modes-v15'
    assert re.fullmatch(r'shinari-gpu-zncc-0\.14\.6-20\d{6}',identity.BUILD_ID)
    text=(Path(__file__).resolve().parents[1]/'src/gpu_worker/pyproject.toml').read_text(encoding='utf-8')
    assert text.splitlines().count('version = "0.14.6"')==1
    assert wc.PROTOCOL_VERSION==worker.PROTOCOL_VERSION=='shinari-gpu-zncc-ipc/3'
