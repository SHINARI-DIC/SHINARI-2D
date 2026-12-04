"""Product-specific clipped-edge peak fitting; numerical gates stay unchanged."""
import os

import cv2
import numpy as np
import pytest

from src.gpu_worker.shinari_gpu_zncc.adapter import (
    ShinariZNCCAdapter, ZNCCIntegrationMode, require_image_edge_policy,
)
from src.gpu_worker.shinari_gpu_zncc.capability import CapabilityReport
from src.gpu_worker.shinari_gpu_zncc.execution import AdaptiveZNCCSession, ExecutionMode
from src.gpu_worker.shinari_gpu_zncc.fused_backend import FusedZNCCOptions
from src.gpu_worker.shinari_gpu_zncc.progressive_backend import ProgressiveZNCCSession
from src.gpu_worker.shinari_gpu_zncc.worker import _WorkerState, _ProtocolViolation


def fixture():
    rng = np.random.default_rng(20261013)
    image = cv2.GaussianBlur(rng.normal(size=(128, 128)), (0, 0), .8)
    raw = np.rint(20 + 215 * (image - image.min()) / np.ptp(image)).astype(np.uint8)
    ref = raw.astype(np.float32)
    current = cv2.warpAffine(raw, np.float32([[1, 0, .35], [0, 1, -.25]]),
        (128, 128), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
    return ref, current, np.array([[7., 71.], [55., 71.]])


@pytest.mark.parametrize("value", [True, None, "", "other", 0, {"one_sided": True}])
def test_policy_rejects_invalid_wire_values(value):
    with pytest.raises(ValueError, match="image_edge_policy"):
        require_image_edge_policy(value)
    state = _WorkerState()
    state.handshake_complete = True
    state.capability = CapabilityReport(available=False, reason_code="test", detail="CPU-only",
                                       python="", platform="")
    with pytest.raises(_ProtocolViolation, match="image_edge_policy"):
        state.initialize({"image_shape": [128, 128], "image_dtype": "<f4", "subset_count": 2,
                          "subpixel_method": "parabola", "image_edge_policy": value})


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_ordinary_adapter_honors_both_product_policies(method):
    ref, current, centers = fixture()
    results = {}
    for policy in ("one_sided", "legacy_zero"):
        with ShinariZNCCAdapter(ref, centers, subset_size=15, search_range=15,
                mode=ZNCCIntegrationMode(), backend="cpu", image_edge_policy=policy) as adapter:
            results[policy] = adapter.process_frame(current, subpixel_method=method)
    assert results["legacy_zero"].u[0] == 0
    assert abs(results["one_sided"].u[0]) > .2
    np.testing.assert_array_equal(results["one_sided"].correlation, results["legacy_zero"].correlation)
    np.testing.assert_array_equal(results["one_sided"].valid, results["legacy_zero"].valid)
    assert results["one_sided"].u[1] == results["legacy_zero"].u[1]


def test_session_records_policy_provenance():
    ref, current, centers = fixture()
    with AdaptiveZNCCSession(ref, centers, subset_size=15, search_range=15,
            integration_mode=ZNCCIntegrationMode(), execution_mode=ExecutionMode.COMPATIBILITY,
            image_edge_policy="legacy_zero") as session:
        assert session.execution_record()["image_edge_policy"] == "legacy_zero"
        frame = session.process_frame(current)
        assert frame.u[0] == 0
        assert session.execution_record()["image_edge_policy"] == "legacy_zero"


def test_provider_refuses_missing_or_other_product_policy():
    from src.gpu.provider import PRODUCT_IMAGE_EDGE_POLICY, Shinari2DIntegrationError, Shinari2DZNCCProvider
    healthy = {"selected_backend": "cuda-fused", "selected_engine": "fused",
        "fused_qualified": True, "numerical_mode": "fast", "input_dtype": "float32",
        "image_edge_policy": PRODUCT_IMAGE_EDGE_POLICY}
    Shinari2DZNCCProvider._require_initial_record(healthy)
    for value in (None, "legacy_zero" if PRODUCT_IMAGE_EDGE_POLICY == "one_sided" else "one_sided"):
        with pytest.raises(Shinari2DIntegrationError, match="image-edge policy"):
            Shinari2DZNCCProvider._require_initial_record({**healthy, "image_edge_policy": value})


def test_client_rejects_invalid_policy_before_worker_start(monkeypatch):
    from src.gpu.worker_client import ShinariGPUWorkerClient
    ref, _, centers = fixture()
    monkeypatch.setattr(ShinariGPUWorkerClient, "_start_worker", lambda self: pytest.fail("invalid policy started worker"))
    with pytest.raises(ValueError, match="image_edge_policy"):
        ShinariGPUWorkerClient(ref, centers, subset_size=15, search_range=15, image_edge_policy=True)


@pytest.mark.skipif(os.environ.get("SHINARI_TEST_CUDA") != "1", reason="explicit isolated CUDA run required")
@pytest.mark.parametrize("method", ["parabola", "gaussian"])
@pytest.mark.parametrize("policy", ["one_sided", "legacy_zero"])
def test_actual_cuda_ordinary_and_progressive_fallback_use_declared_policy(method, policy):
    ref, current, centers = fixture()
    with ShinariZNCCAdapter(ref, centers, subset_size=15, search_range=15,
            mode=ZNCCIntegrationMode(), backend="cpu", image_edge_policy=policy) as cpu:
        expected = cpu.process_frame(current, subpixel_method=method)
    kwargs = {"subset_size": 15, "search_range": 15,
        "integration_mode": ZNCCIntegrationMode(), "execution_mode": ExecutionMode.ACCELERATED,
        "fused_options": FusedZNCCOptions(threads_per_block=512),
        "subpixel_method": method, "image_edge_policy": policy}
    with AdaptiveZNCCSession(ref, centers, **kwargs) as ordinary:
        frame = ordinary.process_frame(current, subpixel_method=method)
        assert ordinary.execution_record()["image_edge_policy"] == policy
        np.testing.assert_allclose(frame.u, expected.u, atol=1e-3)
        np.testing.assert_allclose(frame.v, expected.v, atol=1e-3)
    with ProgressiveZNCCSession(ref, centers, progressive={"subset_sequence": [33, 29, 25, 21, 17, 15],
            "refine_search_radii": [4, 8, 12]}, **kwargs) as progressive:
        frame = progressive.process_frame(current, subpixel_method=method)
        assert progressive.execution_record()["image_edge_policy"] == policy
        assert progressive.execution_record()["progressive"]["diagnostics"]["single_pass_fallback_count"] == 1
        assert frame.rows[0, 10] == 0
        np.testing.assert_allclose(frame.rows[0, 1:3], [expected.u[0], expected.v[0]], atol=1e-3)
