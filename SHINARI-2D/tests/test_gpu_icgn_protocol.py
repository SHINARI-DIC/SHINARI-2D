"""IC-GN worker protocol, session and provider plumbing without a GPU.

The worker state runs with its session forced to COMPATIBILITY mode, so the
integer search uses the OpenCV matcher and IC-GN uses ``NumpyICGNSession``;
the client talks to that state through JSON round trips and real shared
memory.  CUDA-selected sessions are exercised with fake backends only.
"""

from __future__ import annotations

import json
import sys
import threading
import types
from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICParameters
from src.gpu import provider as provider_module
from src.gpu import sampling_probe
from src.gpu.provider import Shinari2DIntegrationError, Shinari2DZNCCProvider
from src.gpu.worker_client import (
    GPUWorkerProtocolError,
    ICGN_ROW_COLUMNS,
    ShinariGPUWorkerClient,
)
from src.gpu_worker.shinari_gpu_zncc.icgn_reference import ROW_COLUMNS
from src.gpu_worker.shinari_gpu_zncc import icgn_reference as ref
from src.gpu_worker.shinari_gpu_zncc import worker as worker_module
from src.gpu_worker.shinari_gpu_zncc.adapter import ZNCCIntegrationMode
from src.gpu_worker.shinari_gpu_zncc.capability import CapabilityReport
from src.gpu_worker.shinari_gpu_zncc.contracts import ZNCCGeometry
from src.gpu_worker.shinari_gpu_zncc.cpu_backend import OpenCVCPUZNCCMatcher
from src.gpu_worker.shinari_gpu_zncc.errors import (
    CUDAUnavailableError,
    UnsupportedWorkloadError,
    ZNCCExecutionError,
)
from src.gpu_worker.shinari_gpu_zncc.execution import (
    AdaptiveZNCCSession,
    ExecutionMode,
    NumpyICGNSession,
    ShinariICGNFrame,
)


SUBSET = 21
SEARCH = 12


def _speckle(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = cv2.GaussianBlur(rng.normal(115.0, 34.0, (size, size)), (0, 0), 0.8)
    return np.clip(np.rint(raw), 0, 255).astype(np.uint8)


def _images() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference, affine-moved current with one decorrelated block, grid centres."""
    reference = _speckle(150, 3)
    warp = np.float32([[1.002, 0.001, 0.37], [-0.001, 0.999, -0.21]])
    current = cv2.warpAffine(
        reference, warp, reference.shape[::-1],
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT,
    )
    current[95:140, 95:140] = _speckle(150, 11)[95:140, 95:140]
    xs = np.arange(15, 136, 10, dtype=np.float64)
    xx, yy = np.meshgrid(xs, xs)
    return reference, current, np.column_stack([xx.ravel(), yy.ravel()])


def _direct_rows(reference, current, centers, settings) -> np.ndarray:
    geometry = ZNCCGeometry(SUBSET, SEARCH)
    with OpenCVCPUZNCCMatcher(reference, centers, geometry, n_workers=1) as matcher:
        compact = matcher.match(current)
    tx = np.round(centers[:, 0]).astype(np.int64)
    ty = np.round(centers[:, 1]).astype(np.int64)
    precomp = ref.prepare_reference(reference, tx, ty, SUBSET)
    prepared = ref.prepare_current(current, settings.interpolation)
    result = ref.run_fixed_reference_icgn(
        compact, geometry, centers, precomp, prepared, reference.shape, settings,
        grid_shape=ref.grid_shape_from_centers(centers),
    )
    return ref.rows_from_result(result, centers, tx, ty)


def _icgn_config(centers, **overrides) -> dict:
    rows, cols = ref.grid_shape_from_centers(centers)
    config = {
        "interpolation": "bspline5",
        "max_iter": 20, "conv_tol": 1.0e-2,
        "reject_zncc": 0.5, "seed_retry": True, "seed_retry_max_dev": 2.0,
        "candidate_switch": False, "candidate_trigger_delta": 0.02,
        "candidate_min_zncc": 0.99, "candidate_min_gain": 0.005,
        "candidate_limit": 3, "candidate_exclusion_radius": 3,
        "grid_rows": rows, "grid_cols": cols, "shape": "affine",
    }
    config.update(overrides)
    return config


def test_client_row_columns_match_the_worker_definition():
    assert ICGN_ROW_COLUMNS == ROW_COLUMNS
    assert worker_module.ICGN_ROW_WIDTH == len(ROW_COLUMNS) == 12


# ----------------------------------------------------------------- session
@pytest.mark.parametrize("interpolation", ["bspline3", "bspline5"])
def test_compatibility_session_icgn_rows_equal_reference_bitwise(interpolation):
    reference, current, centers = _images()
    settings = ref.ICGNSettings(interpolation=interpolation)
    with AdaptiveZNCCSession(
        reference, centers, subset_size=SUBSET, search_range=SEARCH,
        integration_mode=ZNCCIntegrationMode(), cpu_workers=1,
        subpixel_method="icgn", icgn_settings=settings,
    ) as session:
        assert isinstance(session.icgn_session, NumpyICGNSession)
        frame = session.process_frame(current, subpixel_method="icgn")
        record = session.execution_record()
    assert isinstance(frame, ShinariICGNFrame)
    expected = _direct_rows(reference, current, centers, settings)
    assert frame.rows.shape == (len(centers), 12)
    assert np.array_equal(frame.rows, expected, equal_nan=True)
    accepted = ref.accepted_mask(frame.rows[:, 10])
    assert 0 < accepted.sum() < len(centers)
    assert np.all(np.isfinite(frame.rows[accepted, 1:10]))
    assert np.all(np.isnan(frame.rows[~accepted, 1:10]))
    assert record["last_subpixel_method"] == "icgn"
    icgn = record["icgn"]
    assert icgn["interpolation"] == interpolation
    assert icgn["accepted_count"] == int(accepted.sum())
    assert sum(icgn["rejected_counts"].values()) == len(centers) - int(accepted.sum())
    assert icgn["actual_device"] == "cpu"
    json.dumps(record, allow_nan=False)


def test_session_method_mismatch_and_parabola_record():
    reference, current, centers = _images()
    with AdaptiveZNCCSession(
        reference, centers, subset_size=SUBSET, search_range=SEARCH,
        integration_mode=ZNCCIntegrationMode(), cpu_workers=1,
        subpixel_method="icgn",
    ) as session:
        with pytest.raises(ValueError, match="icgn"):
            session.process_frame(current, subpixel_method="parabola")
        assert session.status == "ready"
    with AdaptiveZNCCSession(
        reference, centers, subset_size=SUBSET, search_range=SEARCH,
        integration_mode=ZNCCIntegrationMode(), cpu_workers=1,
    ) as session:
        assert session.icgn_session is None
        with pytest.raises(ValueError, match="icgn"):
            session.process_frame(current, subpixel_method="icgn")
        frame = session.process_frame(current, subpixel_method="gaussian")
        record = session.execution_record()
    assert frame.u.shape == (len(centers),)
    assert record["icgn"] is None
    assert record["last_subpixel_method"] == "gaussian"
    with pytest.raises(ValueError, match="icgn_settings"):
        AdaptiveZNCCSession(
            reference, centers, subset_size=SUBSET, search_range=SEARCH,
            integration_mode=ZNCCIntegrationMode(),
            icgn_settings=ref.ICGNSettings(),
        )


def test_cuda_selected_session_refuses_numpy_icgn():
    reference, current, centers = _images()
    session = AdaptiveZNCCSession(
        reference, centers, subset_size=SUBSET, search_range=SEARCH,
        integration_mode=ZNCCIntegrationMode(), cpu_workers=1,
        subpixel_method="icgn",
    )
    try:
        session.decision = replace(session.decision, selected_backend="cuda-fused")
        with pytest.raises(ZNCCExecutionError, match="NumPy"):
            session.process_frame(current, subpixel_method="icgn")
        assert session.execution_record()["session_failed"] is True
    finally:
        session.close()


def _bare_cuda_session(reference, settings):
    session = object.__new__(AdaptiveZNCCSession)
    session.geometry = ZNCCGeometry(SUBSET, SEARCH)
    session.icgn_settings = settings
    session.decision = types.SimpleNamespace(selected_backend="cuda-fused")
    return session


def test_cuda_selected_icgn_session_uses_cuda_backend_only(monkeypatch):
    reference, _current, centers = _images()
    settings = ref.ICGNSettings(interpolation="bspline5")
    created = []

    class FakeCUDASession:
        def __init__(self, reference, center_x, center_y, subset_size, settings, **kwargs):
            created.append((center_x.copy(), center_y.copy(), subset_size, settings, kwargs))

    name = "src.gpu_worker.shinari_gpu_zncc.icgn_backend"
    fake = types.ModuleType(name)
    fake.FixedReferenceICGNSession = FakeCUDASession
    monkeypatch.setitem(sys.modules, name, fake)
    session = _bare_cuda_session(reference, settings)
    made = session._make_icgn_session(reference, centers, None)
    assert isinstance(made, FakeCUDASession)
    assert not isinstance(made, NumpyICGNSession)
    assert created[0][2] == SUBSET and created[0][3] is settings
    assert created[0][4] == {"device_index": 0}
    session.icgn_settings = settings

    class Unsupported:
        def __init__(self, *args, **kwargs):
            raise NotImplementedError("sampler missing")

    fake.FixedReferenceICGNSession = Unsupported
    with pytest.raises(UnsupportedWorkloadError, match="sampler missing"):
        session._make_icgn_session(reference, centers, None)
    monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(CUDAUnavailableError, match="CUDA IC-GN backend is unavailable"):
        session._make_icgn_session(reference, centers, None)


# ------------------------------------------------------------ worker init
def _icgn_request(icgn):
    return {"subpixel_method": "icgn", "icgn": icgn}


def test_worker_parses_icgn_init_object():
    centers = _images()[2]
    n = len(centers)
    method, settings, grid = worker_module._parse_subpixel_request(
        _icgn_request(_icgn_config(centers, interpolation="bspline3")), n
    )
    assert method == "icgn" and grid == (13, 13)
    assert settings == ref.ICGNSettings(interpolation="bspline3")
    assert worker_module._parse_subpixel_request({"subpixel_method": "gaussian"}, n) == (
        "gaussian", None, None,
    )


@pytest.mark.parametrize(
    ("request_value", "message"),
    [
        ({}, "subpixel_method must be"),
        ({"subpixel_method": "bspline5"}, "subpixel_method must be"),
        ({"subpixel_method": "icgn"}, "icgn must be an object"),
        ({"subpixel_method": "parabola", "icgn": {}}, "require subpixel_method icgn"),
        ({"icgn_override": {"interpolation": "lanczos"}}, "interpolation"),
        ({"icgn_override": {"max_iter": 0}}, "max_iter"),
        ({"icgn_override": {"max_iter": 2.0}}, "max_iter"),
        ({"icgn_override": {"max_iter": True}}, "max_iter"),
        ({"icgn_override": {"max_iter": 100000}}, "max_iter"),
        ({"icgn_override": {"conv_tol": 0.0}}, "conv_tol"),
        ({"icgn_override": {"conv_tol": "0.01"}}, "conv_tol"),
        ({"icgn_override": {"reject_zncc": 1.5}}, "reject_zncc"),
        ({"icgn_override": {"seed_retry": 1}}, "seed_retry"),
        ({"icgn_override": {"seed_retry_max_dev": -1.0}}, "seed_retry_max_dev"),
        ({"icgn_override": {"seed_retry_max_dev": 10 ** 400}}, "seed_retry_max_dev"),
        ({"icgn_override": {"grid_rows": 12}}, "grid_rows \\* grid_cols"),
        ({"icgn_override": {"grid_cols": 0}}, "grid_cols"),
        ({"icgn_override": {"shape": "cubic"}}, "icgn.shape"),
        ({"icgn_override": {"extra": 1}}, "extra=\\['extra'\\]"),
        ({"icgn_drop": "grid_rows"}, "missing=\\['grid_rows'\\]"),
        ({"icgn_drop": "shape"}, "missing=\\['shape'\\]"),
    ],
)
def test_worker_rejects_invalid_icgn_init(request_value, message):
    centers = _images()[2]
    n = len(centers)
    if "icgn_override" in request_value or "icgn_drop" in request_value:
        config = _icgn_config(centers, **request_value.get("icgn_override", {}))
        config.pop(request_value.get("icgn_drop", "__none__"), None)
        request = _icgn_request(config)
    else:
        request = dict(request_value)
    with pytest.raises(worker_module._ProtocolViolation, match=message):
        worker_module._parse_subpixel_request(request, n)


def _descriptor(name, shape, dtype):
    dtype = np.dtype(dtype)
    return {
        "name": name, "shape": list(shape), "dtype": dtype.str,
        "nbytes": int(np.prod(shape)) * dtype.itemsize,
    }


def _ready_state():
    state = worker_module._WorkerState()
    state.handshake_complete = True
    state.capability = CapabilityReport(
        available=False, reason_code="test", detail="CPU-only test",
        python="", platform="",
    )
    return state


@pytest.mark.parametrize(("method", "width"), [("icgn", 6), ("parabola", 12)])
def test_worker_output_descriptor_width_follows_method(method, width):
    centers = _images()[2]
    n = len(centers)
    request = {
        "image_shape": [150, 150], "image_dtype": "<f4", "subset_count": n,
        "subpixel_method": method,
        "shared_memory": {
            "reference": _descriptor("r", (150, 150), np.float32),
            "centers": _descriptor("c", (n, 2), np.float64),
            "current": _descriptor("u", (150, 150), np.float32),
            "output": _descriptor("o", (n, width), np.float64),
        },
    }
    if method == "icgn":
        request["icgn"] = _icgn_config(centers)
    with pytest.raises(worker_module._ProtocolViolation, match="output shape mismatch"):
        _ready_state().initialize(request)


# ----------------------------------------------------- protocol round trip
@pytest.fixture
def compat_worker(monkeypatch):
    real = worker_module.AdaptiveZNCCSession

    def compatibility_session(*args, **kwargs):
        kwargs.update(
            execution_mode=ExecutionMode.COMPATIBILITY, capability=None, cpu_workers=1
        )
        return real(*args, **kwargs)

    monkeypatch.setattr(worker_module, "AdaptiveZNCCSession", compatibility_session)
    state = _ready_state()
    yield state
    state.close()


def _client_for(state) -> ShinariGPUWorkerClient:
    client = object.__new__(ShinariGPUWorkerClient)
    client._owned_shm = {}
    client._all_shm_names = []
    client._execution_record = {}
    client._call_lock = threading.Lock()
    client._poisoned = False
    client._closed = False
    client._cancellation_check = None
    client._process = None
    client._stderr_handle = None
    client._stderr_log_path = None
    client._retain_stderr_log = False
    client.sent = []

    def request(command, body):
        message = json.loads(json.dumps({"command": command, **body}, allow_nan=False))
        client.sent.append(message)
        handler = {"init": state.initialize, "match": state.match}[command]
        return json.loads(json.dumps(handler(message), allow_nan=False))

    client._request = request
    return client


def test_icgn_protocol_round_trip_through_shared_memory(compat_worker):
    reference, current, centers = _images()
    reference = reference.astype(np.float32)
    current = current.astype(np.float32)
    config = _icgn_config(centers)
    client = _client_for(compat_worker)
    try:
        ref_array, center_array = client._validate_init_inputs(reference, centers)
        client._initialize_shared_session(
            ref_array, center_array, subset_size=SUBSET, search_range=SEARCH,
            numerical_mode="fast", frame_count=1, fused_threads=512,
            subpixel_method="icgn", icgn_config=config,
        )
        init = client.sent[0]
        assert init["subpixel_method"] == "icgn" and init["icgn"] == config
        assert init["shared_memory"]["output"]["shape"] == [len(centers), 12]
        with pytest.raises(GPUWorkerProtocolError, match="icgn"):
            client.match(current, subpixel_method="parabola")
        assert len(client.sent) == 1
    finally:
        client._cleanup_shared_memory()

    compat_worker.reset()
    client = _client_for(compat_worker)
    try:
        ref_array, center_array = client._validate_init_inputs(reference, centers)
        client._initialize_shared_session(
            ref_array, center_array, subset_size=SUBSET, search_range=SEARCH,
            numerical_mode="fast", frame_count=1, fused_threads=512,
            subpixel_method="icgn", icgn_config=config,
        )
        rows, record = client.match(current, subpixel_method="icgn")
        match_request = client.sent[-1]
    finally:
        client._cleanup_shared_memory()
    assert match_request["subpixel_method"] == "icgn"
    settings = ref.ICGNSettings(interpolation="bspline5")
    expected = _direct_rows(reference, current, centers, settings)
    assert np.array_equal(rows, expected, equal_nan=True)
    assert record["last_subpixel_method"] == "icgn"
    assert record["icgn"]["accepted_count"] == int(ref.accepted_mask(rows[:, 10]).sum())
    assert record["protocol_version"] == "shinari-gpu-zncc-ipc/3"




def test_parabola_protocol_round_trip_keeps_six_columns(compat_worker):
    reference, current, centers = _images()
    reference = reference.astype(np.float32)
    current = current.astype(np.float32)
    client = _client_for(compat_worker)
    try:
        ref_array, center_array = client._validate_init_inputs(reference, centers)
        client._initialize_shared_session(
            ref_array, center_array, subset_size=SUBSET, search_range=SEARCH,
            numerical_mode="fast", frame_count=1, fused_threads=512,
            subpixel_method="parabola",
        )
        assert "icgn" not in client.sent[0]
        assert client.sent[0]["shared_memory"]["output"]["shape"] == [len(centers), 6]
        rows, record = client.match(current, subpixel_method="gaussian")
    finally:
        client._cleanup_shared_memory()
    assert rows.shape == (len(centers), 6)
    assert record["icgn"] is None


# ---------------------------------------------------------------- provider
def _params(**overrides) -> DICParameters:
    values = dict(
        method="TplMatch", subset_size=SUBSET, step_size=10, search_range=SEARCH,
        update_reference=False, subpixel_method="icgn", icgn_interp="bspline5",
        icgn_fallback="nan", icgn_seed_retry=True, n_workers=1, use_gpu=False,
        strain_source="icgn_affine",
    )
    values.update(overrides)
    return DICParameters(**values)


def test_provider_accepts_only_qualified_icgn_settings():
    assert Shinari2DZNCCProvider.supports_icgn is True
    assert Shinari2DZNCCProvider.provides_affine_gradients is True
    for interp in ("bspline3", "bspline5"):
        provider_module._require_supported(_params(icgn_interp=interp), fused_threads=512)
    provider_module._require_supported(
        _params(strain_source="grid", icgn_seed_retry=False), fused_threads=512
    )
    for overrides, message in [
        ({"icgn_interp": "lanczos"}, "icgn_interp must be bspline3 or bspline5"),
        ({"icgn_fallback": "invalid"}, "icgn_fallback"),
    ]:
        params = _params()
        for name, value in overrides.items():
            setattr(params, name, value)
        with pytest.raises(ValueError, match=message):
            provider_module._require_supported(params, fused_threads=512)
    for overrides in ({"icgn_max_iter": 30}, {"icgn_conv_tol": 1.0e-3}, {"icgn_reject_zncc": 0.6}, {"search_range": 13}, {"subpixel_method": "parabola"}):
        provider_module._require_supported(_params(**overrides), fused_threads=512)
    base = provider_module._parameter_signature(_params())
    provider_module._require_supported(_params(icgn_fallback="parabola"))
    fallback_settings = provider_module._icgn_worker_settings(
        _params(icgn_fallback="parabola"), np.array([[20., 20.]]))
    assert not fallback_settings["seed_retry"] and not fallback_settings["candidate_switch"]
    assert base != provider_module._parameter_signature(_params(icgn_seed_retry=False))
    assert base != provider_module._parameter_signature(_params(icgn_interp="bspline3"))
    parabola = _params(subpixel_method="parabola", strain_source="grid")
    assert provider_module._parameter_signature(parabola) == provider_module._parameter_signature(
        replace(parabola, icgn_interp="bspline5")
    )


def _record(**overrides) -> dict:
    from src.gpu.provider import PRODUCT_IMAGE_EDGE_POLICY
    record = {
        "selected_backend": "cuda-fused", "selected_engine": "fused",
        "fused_qualified": True, "numerical_mode": "fast", "input_dtype": "float32",
        "image_edge_policy": PRODUCT_IMAGE_EDGE_POLICY,
        "last_actual_device": "cuda:0", "last_algorithm": "cupy-fused-shared",
        "last_cpu_verified_subsets": 0, "session_failed": False,
        "last_subpixel_method": "icgn",
        "icgn": {"interpolation": "bspline5", "actual_device": "cuda:0"},
    }
    record.update(overrides)
    return record


def _icgn_rows(n=4) -> np.ndarray:
    rows = np.full((n, 12), np.nan)
    rows[:, 0] = np.arange(n)
    rows[:, 1:10] = 0.25
    rows[:, 10] = 0.0
    rows[:, 11] = 3.0
    rows[-1, 1:10] = np.nan
    rows[-1, 10] = 8.0
    return rows


def _bare_provider(params, n=4):
    provider = object.__new__(Shinari2DZNCCProvider)
    provider._params = params
    provider._subset_count = n
    provider._last_execution_record = {}
    provider._prefetched_rows = None
    provider._prefetched_record = None
    return provider


def test_provider_validates_twelve_column_rows_and_icgn_record():
    provider = _bare_provider(_params())
    matrix = provider._validated_rows(_icgn_rows(), _record())
    assert matrix.shape == (4, 12)
    bad_rows = []
    rows = _icgn_rows()
    rows[0, 10] = 12.0
    bad_rows.append((rows, "outside 0..11"))
    rows = _icgn_rows()
    rows[-1, 2] = 0.0
    bad_rows.append((rows, "rejected IC-GN row"))
    rows = _icgn_rows()
    rows[0, 5] = np.nan
    bad_rows.append((rows, "non-finite accepted"))
    rows = _icgn_rows()
    rows[0, 11] = 21.0
    bad_rows.append((rows, "iteration count"))
    rows = _icgn_rows()
    rows[1, 0] = np.nan
    bad_rows.append((rows, "order or validity"))
    bad_rows.append((_icgn_rows()[:, :6], "shape mismatch"))
    for rows, message in bad_rows:
        with pytest.raises(Shinari2DIntegrationError, match=message):
            provider._validated_rows(rows, _record())
    for record, message in [
        (_record(last_subpixel_method="parabola"), "not refined with IC-GN"),
        (_record(icgn={"interpolation": "bspline3", "actual_device": "cuda:0"}),
         "interpolation differs"),
        (_record(icgn={"interpolation": "bspline5", "actual_device": "cpu"}),
         "not executed on CUDA"),
        (_record(icgn=None), "no IC-GN section"),
    ]:
        with pytest.raises(Shinari2DIntegrationError, match=message):
            provider._validated_rows(_icgn_rows(), record)
    with pytest.raises(Shinari2DIntegrationError, match="match_rows"):
        provider.match(np.zeros((1, 1), np.uint8), subpixel_method="icgn")


def test_provider_initialize_sends_icgn_settings_and_grid(monkeypatch):
    reference, _current, centers = _images()
    reference = reference.astype(np.float32)
    calls = {}

    class Lease:
        def __init__(self, _path):
            pass

        def acquire(self):
            pass

        def close(self):
            pass

    class Client:
        def __init__(self, reference_arg, centers_arg, **kwargs):
            calls.update(kwargs)
            self.execution_record = _record(last_subpixel_method="")

        def close(self):
            pass

    provider = Shinari2DZNCCProvider(
        frame_count=2, device_lease_factory=Lease, worker_client_factory=Client,
    )
    provider.initialize(reference, centers, _params(icgn_interp="bspline5"))
    assert calls["subpixel_method"] == "icgn"
    assert calls["icgn"] == _icgn_config(
        centers, interpolation="bspline5", candidate_switch=True
    )
    provider.close()
    provider.initialize(
        reference, centers, _params(subpixel_method="parabola", strain_source="grid")
    )
    assert calls["subpixel_method"] == "parabola" and calls["icgn"] is None
    provider.close()
    with pytest.raises(ValueError, match="rectangular grid|row-major"):
        provider.initialize(reference, centers[:-1], _params())


def test_worker_init_rejects_uint8_images(compat_worker):
    reference, current, centers = _images()
    client = _client_for(compat_worker)
    try:
        # Allocate real shared buffers as the existing round-trip does, but
        # deliberately bypass the new client dtype rejection to test worker init.
        with pytest.raises(worker_module._ProtocolViolation, match="image_dtype must be float32") as caught:
            client._initialize_shared_session(
                reference, centers, subset_size=SUBSET, search_range=SEARCH,
                numerical_mode="fast", frame_count=1, fused_threads=512,
                subpixel_method="parabola",
            )
        response = worker_module._failure(7, "protocol", caught.value)
        assert response["ok"] is False
        assert "image_dtype must be float32" in response["error"]["message"]
    finally:
        client._cleanup_shared_memory()


def test_icgn_protocol_round_trip_bspline5(compat_worker):
    """Client -> worker -> client with interpolation bspline5 (CPU-only worker)."""
    reference, current, centers = _images()
    reference = reference.astype(np.float32)
    current = current.astype(np.float32)
    config = _icgn_config(centers, interpolation="bspline5")
    client = _client_for(compat_worker)
    try:
        ref_array, center_array = client._validate_init_inputs(reference, centers)
        client._initialize_shared_session(
            ref_array, center_array, subset_size=SUBSET, search_range=SEARCH,
            numerical_mode="fast", frame_count=1, fused_threads=512,
            subpixel_method="icgn", icgn_config=config,
        )
        assert client.sent[0]["icgn"]["interpolation"] == "bspline5"
        rows, record = client.match(current, subpixel_method="icgn")
    finally:
        client._cleanup_shared_memory()
    settings = ref.ICGNSettings(interpolation="bspline5")
    expected = _direct_rows(reference, current, centers, settings)
    assert np.array_equal(rows, expected, equal_nan=True)
    accepted = ref.accepted_mask(rows[:, 10])
    assert 0 < accepted.sum() < len(centers)
    assert record["icgn"]["interpolation"] == "bspline5"
    assert record["icgn"]["settings"]["interpolation"] == "bspline5"
    assert record["icgn"]["actual_device"] == "cpu"


def test_provider_init_dict_for_bspline5():
    _reference, _current, centers = _images()
    settings = provider_module._icgn_worker_settings(_params(icgn_interp="bspline5"), centers)
    assert settings["interpolation"] == "bspline5"
    assert (settings["grid_rows"], settings["grid_cols"]) == (13, 13)


@pytest.mark.parametrize('algorithm', ['cupy-fused-shared', 'cupy-fused-global'])
def test_provider_accepts_only_device_fused_algorithm_variants(algorithm):
    Shinari2DZNCCProvider._require_frame_record(_record(last_algorithm=algorithm))
    with pytest.raises(Shinari2DIntegrationError):
        Shinari2DZNCCProvider._require_frame_record(_record(last_algorithm='cpu'))
