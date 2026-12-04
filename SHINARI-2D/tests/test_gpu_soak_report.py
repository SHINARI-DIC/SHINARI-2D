"""Test the IC-GN report of scripts/gpu_qualification/soak_cuda.py without CUDA.

Stand-ins replace the CUDA matcher and the CUDA IC-GN session, so nothing here
needs CuPy or a GPU. The report must retain the session metadata and the
written file must still be accepted by the qualification recorder.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
GPU_QUALIFICATION_DIR = REPO_ROOT / "scripts" / "gpu_qualification"
SOAK_PATH = GPU_QUALIFICATION_DIR / "soak_cuda.py"
RECORDER_PATH = GPU_QUALIFICATION_DIR / "record_product_qualification.py"
ICGN_SOAK_REPORT = "case_L-icgn.json"


def _load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    original_path = sys.path
    original_contents = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path = original_path
        sys.path[:] = original_contents
    return module


@pytest.fixture
def soak(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return _load_script(SOAK_PATH, "gpu_soak_report_test")


@dataclass
class _Capability:
    available: bool = True


class _Pool:
    def used_bytes(self) -> int:
        return 4096


class _Matcher:
    def __init__(self, reference, centers, geometry, options=None):
        self.memory_pool = _Pool()

    def match(self, current):
        return SimpleNamespace(
            kernel_ms=2.0, actual_device="cuda:0", algorithm="stand-in-zncc",
            cpu_verified_subsets=0,
        )

    def close(self) -> None:
        pass


class _SessionBase:
    """Stand-in for the parts of the CUDA IC-GN session that the soak calls."""

    algorithm = "stand-in-icgn"

    def _stand_in(self, center_x, center_y) -> None:
        self.memory_pool = _Pool()
        self.precomp = SimpleNamespace(center_x=center_x, center_y=center_y)
        self.last_kernel_ms = 0.0
        self.last_prefilter_ms = 0.0

    def prepare_frame(self, current):
        self.last_kernel_ms = 3.0
        self.last_prefilter_ms = 0.5
        return ("prepared", current.shape)

    def refine_batch(self, *args, **kwargs):  # pragma: no cover - never called
        raise AssertionError("the stand-in frame does not refine")

    def close(self) -> None:
        pass


def _plain_session(**attributes):
    """Session class that states only the given attributes."""

    class Session(_SessionBase):
        def __init__(self, reference, center_x, center_y, subset_size, settings, *, device_index=0):
            self.device_index = device_index
            self.threads = 128
            for name, value in attributes.items():
                setattr(self, name, value)
            self._stand_in(center_x, center_y)

    return Session


def _session_from_the_cuda_class(soak, monkeypatch, **constructor_arguments):
    """Session class whose attributes are set by the real CUDA session class.

    The real constructor runs with the arguments that the soak passes, up to
    the point where it asks for CuPy; that request is replaced by an error, so
    no GPU is touched. Everything the constructor stored before that point
    (the thread count, the device index) is the real value.
    """
    real_class = soak.FixedReferenceICGNSession
    backend = sys.modules[real_class.__module__]

    def no_cuda():
        raise backend.CUDAUnavailableError("CuPy is not used in this test")

    monkeypatch.setattr(backend, "_require_cupy", no_cuda)

    class Session(_SessionBase, real_class):
        def __init__(self, reference, center_x, center_y, subset_size, settings, **kwargs):
            with pytest.raises(backend.CUDAUnavailableError):
                real_class.__init__(
                    self, reference, center_x, center_y, subset_size, settings,
                    **kwargs, **constructor_arguments,
                )
            self._stand_in(center_x, center_y)

    return Session


def _run_icgn_soak(soak, monkeypatch, tmp_path, session_class, *, interpolation, frames=3):
    def run_fixed(compact, geometry, centers, precomp, prepared, shape, settings, *, refine, grid_shape):
        status = np.zeros(len(centers), dtype=np.uint8)
        return SimpleNamespace(status=status, accepted=status <= 1, retry_rounds=0, rescued=0)

    def rows_from(frame, centers, center_x, center_y):
        rows = np.zeros((len(centers), 12))
        rows[:, 0] = np.arange(len(centers))
        return rows

    monkeypatch.setattr(soak, "probe_cuda", lambda: _Capability())
    monkeypatch.setattr(soak, "CupyFusedZNCCMatcher", _Matcher)
    monkeypatch.setattr(soak, "FixedReferenceICGNSession", session_class)
    monkeypatch.setattr(soak, "run_fixed_reference_icgn", run_fixed)
    monkeypatch.setattr(soak, "rows_from_result", rows_from)
    monkeypatch.setattr(soak, "result_digest", lambda result, geometry: "compact")
    monkeypatch.setattr(soak, "source_sha256", lambda: "0" * 64)
    output = tmp_path / "soak.json"
    monkeypatch.setattr(sys, "argv", [
        "soak_cuda.py", "--frames", str(frames), "--warmup", "1", "--size", "200",
        "--numerical-mode", "fast", "--subpixel", "icgn", "--icgn-interp", interpolation,
        "--output", str(output),
    ])
    exit_code = soak.main()
    return exit_code, json.loads(output.read_text(encoding="utf-8")), output






def test_report_reads_the_attributes_that_the_cuda_session_sets(
    soak, monkeypatch, tmp_path, capsys,
):
    # The soak uses the default thread count and device 0;
    # the report must retain those session attributes.
    session_class = _session_from_the_cuda_class(soak, monkeypatch)
    exit_code, payload, _output = _run_icgn_soak(
        soak, monkeypatch, tmp_path, session_class, interpolation="bspline5",
    )
    assert exit_code == 0
    assert payload["case"]["icgn_threads_per_block"] == 128
    assert payload["icgn_actual_device"] == "cuda:0"
    assert payload["icgn_algorithm"] == "stand-in-icgn"
    capsys.readouterr()




def test_written_report_is_accepted_by_the_recorder(soak, monkeypatch, tmp_path, capsys):
    session_class = _session_from_the_cuda_class(soak, monkeypatch)
    exit_code, payload, output = _run_icgn_soak(
        soak, monkeypatch, tmp_path, session_class, interpolation="bspline5", frames=100,
    )
    assert exit_code == 0
    assert payload["actual_cuda_frames"] == 100
    recorder = _load_script(RECORDER_PATH, "gpu_soak_report_recorder_test")
    # The recorder's own reader rejects duplicate keys and non-finite numbers.
    written, _raw = recorder._read_json_object(output)
    assert written == payload
    recorder._validate_primary_report(ICGN_SOAK_REPORT, written)
    # The recorder still refuses a report of another interpolation.
    written["icgn_interp"] = "bspline3"
    with pytest.raises(ValueError, match="lacks required GPU evidence"):
        recorder._validate_primary_report(ICGN_SOAK_REPORT, written)
    capsys.readouterr()
