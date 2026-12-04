"""Test cancellation polling during a control-reply wait.

The client uses an in-memory process stub and an empty response queue.
"""

from __future__ import annotations

import io
import queue
from types import SimpleNamespace
import time

import pytest

from src.gpu.worker_client import (
    GPUWorkerCancelledError,
    ShinariGPUWorkerClient,
)


def test_control_wait_polls_product_cancellation() -> None:
    checks = 0

    def cancelled() -> bool:
        nonlocal checks
        checks += 1
        # Entry check, first wait-loop check, then cancellation after one
        # bounded queue wait.
        return checks >= 3

    client = object.__new__(ShinariGPUWorkerClient)
    client._process = SimpleNamespace(
        stdin=io.BytesIO(),
        poll=lambda: None,
    )
    client._request_id = 0
    client._response_queue = queue.Queue()
    client._timeout_s = 60.0
    client._stderr_log_path = None
    client._cancellation_check = cancelled

    started = time.monotonic()
    with pytest.raises(GPUWorkerCancelledError, match="cancelled"):
        client._request("handshake", {})
    elapsed = time.monotonic() - started

    assert checks == 3
    assert 0.05 <= elapsed < 0.5


def _closing_client(check):
    """A client stub whose cleanup steps are recorded instead of run."""
    import threading

    client = object.__new__(ShinariGPUWorkerClient)
    client._closed = False
    client._poisoned = False
    client._retain_stderr_log = False
    client._call_lock = threading.Lock()
    client._cancellation_check = check
    client._process = SimpleNamespace(stdin=io.BytesIO(), poll=lambda: None,
                                      wait=lambda timeout=None: 0)
    client._request_id = 0
    client._response_queue = queue.Queue()
    client._timeout_s = 0.05
    client._initialization_timeout_s = 0.05
    client._stderr_log_path = None
    client.steps = []
    client._abort_and_cleanup = lambda: client.steps.append("abort_and_cleanup")
    client._stop_process = lambda: client.steps.append("stop_process")
    client._cleanup_shared_memory = lambda: client.steps.append("cleanup_shared_memory")
    client._finalize_stderr_log = lambda: client.steps.append("finalize_stderr_log")
    return client


def _failing_check() -> bool:
    raise RuntimeError("product cancellation callback failed")


@pytest.mark.parametrize("check", [lambda: True, _failing_check],
                         ids=["cancelled", "failing_check"])
def test_close_after_cancellation_cleans_up_without_a_close_request(check) -> None:
    client = _closing_client(check)
    client.close()  # No GPUWorkerCancelledError: stopping is not a failure.
    assert client.steps == ["abort_and_cleanup"]
    assert client._process.stdin.getvalue() == b"", "no close request is sent"
    assert client._closed and not client._poisoned
    assert client._retain_stderr_log is False, "the worker log is not kept"
    client.close()
    assert client.steps == ["abort_and_cleanup"]


def test_close_without_cancellation_still_sends_the_close_request() -> None:
    from src.gpu.worker_client import GPUWorkerProtocolError, _read_message

    client = _closing_client(lambda: False)
    # The stub worker never replies: the existing timeout path is unchanged.
    with pytest.raises(GPUWorkerProtocolError, match="during close"):
        client.close()
    assert _read_message(io.BytesIO(client._process.stdin.getvalue()))["command"] == "close"
    assert client._closed and client._poisoned and client._retain_stderr_log is True
    assert client.steps == ["abort_and_cleanup", "stop_process",
                            "cleanup_shared_memory", "finalize_stderr_log"]


def test_control_request_retries_partial_writes():
    from src.gpu.worker_client import _read_message, _write_message

    class PartialWriter(io.BytesIO):
        def write(self, value):
            return super().write(value[:3])

    stream = PartialWriter()
    request = {"command": "handshake", "name": "検査"}
    _write_message(stream, request)
    stream.seek(0)
    assert _read_message(stream) == request


def test_identity_mismatch_and_malformed_result_rows_are_rejected():
    import numpy as np
    from pathlib import Path
    from src.gpu.worker_client import (
        _load_expected_runtime_identity, _validate_runtime_identity,
        GPUWorkerRuntimeMismatchError, GPUWorkerProtocolError,
    )

    expected = _load_expected_runtime_identity(Path(__file__).resolve().parents[1])
    actual = {**expected, "build_id": expected["build_id"] + "-changed"}
    with pytest.raises(GPUWorkerRuntimeMismatchError, match="build_id"):
        _validate_runtime_identity(actual, expected)
    client = object.__new__(ShinariGPUWorkerClient)
    client._subset_count = 2
    invalid_rows = np.array([[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]], dtype=float)
    with pytest.raises(GPUWorkerProtocolError, match="row index"):
        client._validate_rows(invalid_rows)


def _icgn_client(subset_count: int = 4):
    from src.gpu.worker_client import ICGN_ROW_WIDTH

    client = object.__new__(ShinariGPUWorkerClient)
    client._subset_count = subset_count
    client._row_width = ICGN_ROW_WIDTH
    client._subpixel_method = "icgn"
    client._icgn_config = {"max_iter": 20}
    return client


def _icgn_rows(subset_count: int = 4):
    import numpy as np

    rows = np.full((subset_count, 12), np.nan)
    rows[:, 0] = np.arange(subset_count)
    rows[:, 1:10] = 0.5
    rows[:, 10] = [0.0, 1.0] + [8.0] * (subset_count - 2)
    rows[:, 11] = [4.0, 20.0] + [2.0] * (subset_count - 2)
    rows[2:, 1:10] = np.nan
    return rows


def test_protocol_version_is_shared_by_client_and_worker():
    from src.gpu import worker_client
    from src.gpu_worker.shinari_gpu_zncc import worker

    assert worker_client.PROTOCOL_VERSION == "shinari-gpu-zncc-ipc/3"
    assert worker.PROTOCOL_VERSION == worker_client.PROTOCOL_VERSION
    assert worker._ICGN_REQUEST_KEYS == worker_client._ICGN_CONFIG_KEYS


def test_icgn_rows_with_accepted_and_rejected_subsets_are_valid():
    client = _icgn_client()
    client._validate_rows(_icgn_rows())
    client._validate_icgn_accepted_count(_icgn_rows(), {"accepted_count": 2})


def test_six_column_rows_still_use_the_legacy_rule():
    import numpy as np

    client = object.__new__(ShinariGPUWorkerClient)
    client._subset_count = 2
    rows = np.array([[0, 1, 2, 3, 4, 5], [-1] + [np.nan] * 5], dtype=float)
    client._validate_rows(rows)
    from src.gpu.worker_client import GPUWorkerProtocolError

    with pytest.raises(GPUWorkerProtocolError, match="shape mismatch"):
        _icgn_client(2)._validate_rows(rows)


@pytest.mark.parametrize(
    ("row", "column", "value", "message"),
    [
        (2, 10, 12.0, "outside 0..11"),
        (2, 10, -1.0, "outside 0..11"),
        (2, 10, 2.5, "integer code"),
        (2, 10, float("nan"), "integer code"),
        (2, 1, 0.25, "NaN payloads"),
        (3, 9, 0.0, "NaN payloads"),
        (0, 5, float("nan"), "must be finite"),
        (1, 6, float("inf"), "must be finite"),
        (1, 0, float("nan"), "row index"),
        (1, 0, -1.0, "row index"),
        (0, 11, -1.0, "iterations"),
        (0, 11, 1.5, "iterations"),
        (0, 11, 21.0, "exceed max_iter"),
    ],
)
def test_malformed_icgn_rows_are_rejected(row, column, value, message):
    from src.gpu.worker_client import GPUWorkerProtocolError

    rows = _icgn_rows()
    rows[row, column] = value
    with pytest.raises(GPUWorkerProtocolError, match=message):
        _icgn_client()._validate_rows(rows)


@pytest.mark.parametrize("reported", [1, 3, None, True, 2.0])
def test_icgn_accepted_count_must_match_rows(reported):
    from src.gpu.worker_client import GPUWorkerProtocolError

    with pytest.raises(GPUWorkerProtocolError, match="accepted count"):
        _icgn_client()._validate_icgn_accepted_count(
            _icgn_rows(), {"accepted_count": reported}
        )


def test_icgn_init_configuration_is_validated_and_normalized():
    import numpy as np
    from src.gpu.worker_client import _subpixel_configuration

    config = {
        "interpolation": "bspline3", "max_iter": np.int64(20),
        "conv_tol": np.float64(0.01), "reject_zncc": 0.5,
        "seed_retry": np.bool_(True), "seed_retry_max_dev": 2,
        "candidate_switch": False, "candidate_trigger_delta": 0.02,
        "candidate_min_zncc": 0.99, "candidate_min_gain": 0.005,
        "candidate_limit": 3, "candidate_exclusion_radius": 3,
        "grid_rows": 3, "grid_cols": 4, "shape": "quadratic",
    }
    method, normalized = _subpixel_configuration("icgn", config, 12)
    assert method == "icgn"
    assert normalized == {
        "interpolation": "bspline3", "max_iter": 20,
        "conv_tol": 0.01, "reject_zncc": 0.5, "seed_retry": True,
        "seed_retry_max_dev": 2.0, "grid_rows": 3, "grid_cols": 4,
        "candidate_switch": False, "candidate_trigger_delta": 0.02,
        "candidate_min_zncc": 0.99, "candidate_min_gain": 0.005,
        "candidate_limit": 3, "candidate_exclusion_radius": 3, "shape": "quadratic",
    }
    assert all(type(value) in (str, int, float, bool) for value in normalized.values())
    assert _subpixel_configuration("gaussian", None, 12) == ("gaussian", None)
    assert _subpixel_configuration("icgn", {**config, "interpolation": "bspline5"}, 12)[1]["interpolation"] == "bspline5"
    for method, icgn, count, message in [
        ("icgn", None, 12, "mapping"),
        ("parabola", config, 12, "require subpixel_method icgn"),
        ("bspline5", None, 12, "subpixel_method must be"),
        ("icgn", config, 13, "grid_rows"),
        ("icgn", {**config, "interpolation": "lanczos"}, 12, "interpolation"),
        ("icgn", {**config, "extra": 1}, 12, "extra"),
        ("icgn", {key: value for key, value in config.items() if key != "grid_rows"}, 12, r"missing=\['grid_rows'\]"),
        ("icgn", {**config, "conv_tol": float("nan")}, 12, "conv_tol"),
        ("icgn", {**config, "seed_retry": 1}, 12, "seed_retry"),
    ]:
        with pytest.raises(ValueError, match=message):
            _subpixel_configuration(method, icgn, count)
