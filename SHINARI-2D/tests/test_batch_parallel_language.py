"""Test display-language propagation to parallel batch workers.

Executor stubs check the language passed to each job. A process-pool test
checks that a worker returns an English filter-cutoff warning.
"""

from __future__ import annotations

import os
import queue
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from src import i18n
from src.core.dic_engine import DICParameters
from src.gui.batch_panel import (
    BatchAnalysisThread,
    BatchJob,
    _params_to_picklable_dict,
    _run_one_job_in_subprocess,
)


_CPU_PLAN = {
    "requested_mode": "cpu",
    "backend": "cpu",
    "reason": "CPU only",
    "reason_code": "cpu_requested",
}


@pytest.fixture
def english_screen():
    previous = i18n.get_language()
    i18n.set_language("en")
    try:
        yield
    finally:
        i18n.set_language(previous)


def _write_sequence(folder: Path, count: int = 4) -> Path:
    folder.mkdir(parents=True)
    rng = np.random.default_rng(11)
    base = (rng.random((64, 64)) * 255).astype(np.uint8)
    for index in range(count):
        assert cv2.imwrite(
            str(folder / f"Img{index:06d}.tif"), np.roll(base, index, axis=1),
        )
    return folder


def test_parent_passes_its_language_to_every_parallel_child(
    app, tmp_path, monkeypatch, english_screen,
):
    # Exercise the mocked outer pool even on a busy or low-core host.
    monkeypatch.setenv("SHINARI_FRAME_WORKERS", "4")
    monkeypatch.setattr("src.core.hardware.available_memory_bytes", lambda: 8 * 1024 ** 3)
    submitted: list[dict] = []

    class DoneFuture:
        def running(self) -> bool:
            return False

        def done(self) -> bool:
            return True

        def cancelled(self) -> bool:
            return False

        def cancel(self) -> bool:
            return False

        def result(self):
            return {"status": "ok", "project_dir": "saved.dicproj"}

    class FakeExecutor:
        def __init__(self, max_workers: int) -> None:
            self.max_workers = max_workers

        def submit(self, _fn, *_args, **kwargs):
            submitted.append(kwargs)
            return DoneFuture()

        def shutdown(self, *, wait: bool, cancel_futures: bool) -> None:
            pass

    class EmptyProgressQueue:
        def get_nowait(self):
            raise queue.Empty

    class FakeEvent:
        def set(self) -> None:
            pass

        def is_set(self) -> bool:
            return False

    class FakeManager:
        def Queue(self):
            return EmptyProgressQueue()

        def Event(self):
            return FakeEvent()

        def shutdown(self) -> None:
            pass

    jobs = [
        BatchJob(
            path=Path(f"video_{index}.avi"), fps=30.0, start_frame=0,
            end_frame=2, step=1, n_source_frames=2,
        )
        for index in range(2)
    ]
    worker = BatchAnalysisThread(
        jobs=jobs, params=DICParameters(), save_root=tmp_path, max_workers=2,
    )
    monkeypatch.setattr("src.gui.batch_panel.ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(
        "src.gui.batch_panel.multiprocessing.Manager", FakeManager,
    )
    monkeypatch.setattr(
        "src.gui.batch_panel.wait",
        lambda pending, **_kwargs: (set(pending), set()),
    )

    worker._run_parallel()

    assert len(submitted) == 2
    assert all(kwargs.get("language") == "en" for kwargs in submitted)


def test_spawned_child_writes_the_warning_in_the_parent_language(
    tmp_path, english_screen,
):
    sequence = _write_sequence(tmp_path / "sequence")
    params = DICParameters(subset_size=21, step_size=10, search_range=6)
    job = {
        "path": str(sequence),
        "output_basename": "child_language",
        "n_source_frames": 4,
        "start_frame": 0,
        "end_frame": 4,
        "step": 1,
        "fps": 30.0,
    }
    # 100 Hz is above the 15 Hz Nyquist frequency of 30 images/s, so the
    # worker returns an English warning containing the lowered cutoff.
    extra_preset = {"tf_apply_on_output": True, "tf_lp_on": True, "tf_lp_hz": 100.0}

    with ProcessPoolExecutor(max_workers=1) as executor:
        result = executor.submit(
            _run_one_job_in_subprocess,
            job,
            _params_to_picklable_dict(params),
            str(tmp_path / "out"),
            str(tmp_path / "csv"),
            True,
            False,
            None,
            1,
            extra_preset=extra_preset,
            parent_execution_plan=_CPU_PLAN,
            language=i18n.get_language(),
        ).result(timeout=300)

    assert result["status"] == "ok", result.get("message")
    warning = result["warning"]
    assert "14.85 Hz" in warning
    assert "Nyquist" in warning
    assert "ナイキスト" not in warning


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize(
    "plan",
    [
        "not a plan",
        {"requested_mode": "unknown", "backend": "cpu", "reason": "", "reason_code": ""},
        {"requested_mode": "auto", "backend": "gpu", "reason": "", "reason_code": ""},
    ],
    ids=["unreadable", "unknown-mode", "gpu-backend"],
)
def test_parallel_child_plan_guard_shows_a_user_facing_message(
    tmp_path, plan, language,
):
    """An inconsistent parent plan is reported without internal vocabulary."""
    sequence = _write_sequence(tmp_path / "sequence", count=2)
    previous = i18n.get_language()
    i18n.set_language(language)
    try:
        result = _run_one_job_in_subprocess(
            {
                "path": str(sequence),
                "output_basename": "plan_guard",
                "n_source_frames": 2,
                "start_frame": 0,
                "end_frame": 2,
                "step": 1,
                "fps": 30.0,
            },
            _params_to_picklable_dict(DICParameters()),
            str(tmp_path / "out"),
            None,
            False,
            False,
            None,
            1,
            parent_execution_plan=plan,
        )
    finally:
        i18n.set_language(previous)

    assert result["status"] == "failed"
    message = result["message"]
    assert message.count("\n") == 1
    if language == "ja":
        assert "計算装置の準備を完了できませんでした。" in message
        assert "ログを添えて報告" in message
        internal_terms = ("実行計画", "GPU候補", "CPU並列ジョブ", "開始前確認")
    else:
        assert "The compute device could not be prepared." in message
        assert "report it with the log" in message
        internal_terms = ("execution plan", "GPU candidate", "parallel CPU job", "preflight")
    for term in internal_terms:
        assert term not in message
