"""test_parallel_batch.py -- Correctness tests for frame-level process parallelism."""
from __future__ import annotations
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import cv2
import pytest
from src.core.dic_engine import DICEngine, DICParameters
from src.core.parallel_batch import should_use_parallel

W, H = 300, 220
ROI = (30, 30, W - 60, H - 60)


def _analyze_in_order(ref, roi, params, frames, **kwargs):
    """Run the production streaming path and flatten its chunks in input order."""
    from src.core.parallel_batch import iter_chunk_results

    return [
        result
        for _start, _frames, chunk_results in iter_chunk_results(
            ref, roi, params, frames, **kwargs,
        )
        for result in chunk_results
    ]


def _speckle(seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W), np.float64)
    img[rng.integers(0, H, W*H//25), rng.integers(0, W, W*H//25)] = 255.0
    return (cv2.GaussianBlur(img, (0, 0), 1.0) / img.max() * 255).astype(np.uint8)


def _deform(ref, k):
    M = np.float32([[1 + 0.001*k, 0, 0.3*k], [0, 1, 0.1*k]])
    return cv2.warpAffine(ref, M, (W, H), flags=cv2.INTER_CUBIC)


@pytest.mark.slow
@pytest.mark.parametrize("subpixel", ["parabola", "gaussian"])
def test_parallel_matches_sequential(subpixel):
    """Compare parallel u and exx with a sequential baseline using allclose."""
    ref = _speckle()
    frames = [_deform(ref, k + 1) for k in range(24)]
    p_seq = DICParameters(method="TplMatch", subset_size=15, step_size=11,
                          search_range=18, update_reference=False, n_workers=1,
                          subpixel_method=subpixel)
    e = DICEngine(p_seq); e.set_reference_image(ref, ROI)
    try:
        seq = [e.process_frame(f) for f in frames]
    finally:
        e.close()

    p_par = DICParameters(method="TplMatch", subset_size=15, step_size=11,
                          search_range=18, update_reference=False, n_workers=1,
                          subpixel_method=subpixel)
    par = _analyze_in_order(ref, ROI, p_par, frames, n_procs=4, chunk=3)

    assert len(par) == len(seq)
    for a, b in zip(seq, par):
        assert np.allclose(a.u, b.u, equal_nan=True)
        assert np.allclose(a.exx, b.exx, equal_nan=True)


def test_parallel_preserves_order():
    """Results are returned in input-frame order (verified with a deformation
    whose u mean changes monotonically)."""
    ref = _speckle()
    frames = [_deform(ref, k + 1) for k in range(12)]
    p = DICParameters(method="TplMatch", subset_size=15, step_size=11,
                      search_range=18, update_reference=False, subpixel_method="parabola")
    par = _analyze_in_order(ref, ROI, p, frames, n_procs=3, chunk=2)
    assert len(par) == len(frames)
    means = [float(np.nanmean(r.u)) for r in par]
    assert np.isfinite(means).all()
    assert np.all(np.diff(means) > 0.0)  # tx=0.3k increases strictly


def test_parallel_rejects_update_reference():
    ref = _speckle()
    p = DICParameters(method="TplMatch", update_reference=True, subpixel_method="icgn")
    with pytest.raises(ValueError):
        _analyze_in_order(ref, ROI, p, [ref], n_procs=2)


def test_frame_parallel_rejects_adaptive_reference():
    """Adaptive reference carries subset state across frames and must never
    be split into independent process chunks."""
    from src.core.parallel_batch import iter_chunk_results

    ref = _speckle()
    p = DICParameters(method="TplMatch", update_reference=False,
                      adaptive_reference=True)
    with pytest.raises(ValueError):
        list(iter_chunk_results(ref, ROI, p, [ref], n_procs=2))
    assert should_use_parallel(p, 100) is False


def test_should_use_parallel_gating(monkeypatch):
    # Fix the core count to isolate reference-mode and frame-count eligibility.
    import src.core.parallel_batch as parallel_batch
    monkeypatch.setattr(parallel_batch.os, "cpu_count", lambda: 8)
    pf = DICParameters(update_reference=False)
    pt = DICParameters(update_reference=True, subpixel_method="icgn")
    pa = DICParameters(update_reference=False, adaptive_reference=True)
    assert should_use_parallel(pf, 100) is True
    assert should_use_parallel(pt, 100) is False      # sequential (updating) mode is not eligible
    assert should_use_parallel(pa, 100) is False      # adaptive state is also sequential
    assert should_use_parallel(pf, 5) is False         # too few frames

    # Two cores make the fixed-reference plan ineligible.
    monkeypatch.setattr(parallel_batch.os, "cpu_count", lambda: 2)
    assert should_use_parallel(pf, 100) is False


def test_streamed_indices_cover_frames_and_exx_matches_sequential():
    """Check streamed index coverage and exx against a sequential baseline."""
    from src.core.parallel_batch import iter_chunk_results
    ref = _speckle()
    frames = [_deform(ref, k + 1) for k in range(20)]
    # sequential baseline
    p = DICParameters(method="TplMatch", subset_size=15, step_size=11,
                      search_range=18, update_reference=False, n_workers=1,
                      subpixel_method="gaussian")
    e = DICEngine(p); e.set_reference_image(ref, ROI)
    try:
        seq = [e.process_frame(f) for f in frames]
    finally:
        e.close()
    # streaming parallel (iterator input)
    collected = []
    for start, fchunk, rchunk in iter_chunk_results(
            ref, ROI, p, iter(frames), n_procs=4, chunk=3, max_inflight=3):
        assert len(fchunk) == len(rchunk)
        for off, r in enumerate(rchunk):
            collected.append((start + off, r))
    collected.sort(key=lambda t: t[0])
    assert [i for i, _ in collected] == list(range(len(frames)))  # covers every index
    for (i, r) in collected:
        assert np.allclose(r.exx, seq[i].exx, equal_nan=True)


def test_iter_chunk_results_cancel():
    """Stops early once is_cancelled returns True."""
    from src.core.parallel_batch import iter_chunk_results
    ref = _speckle()
    frames = [_deform(ref, k + 1) for k in range(40)]
    p = DICParameters(method="TplMatch", subset_size=15, step_size=11,
                      search_range=18, update_reference=False, subpixel_method="parabola")
    seen = 0
    cancellation_observed = False

    def is_cancelled():
        nonlocal cancellation_observed
        cancelled = seen >= 3
        cancellation_observed |= cancelled
        return cancelled

    for _ in iter_chunk_results(ref, ROI, p, iter(frames), n_procs=2, chunk=2,
                                is_cancelled=is_cancelled):
        seen += 1
    assert 3 <= seen <= 6  # reached cancellation, then stopped before all chunks
    assert cancellation_observed


def test_iter_chunk_results_staged_submission_preserves_order(monkeypatch):
    """Check the submission window, yielded indices, and final status callback."""
    from src.core import hardware, parallel_batch
    from src.core.parallel_batch import iter_chunk_results
    # Fix available memory so the planner can select process-pool execution.
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    pool_workers = []
    submitted_starts = []

    class ObservedProcessPool(parallel_batch.ProcessPoolExecutor):
        def __init__(self, *args, **kwargs):
            pool_workers.append(kwargs["max_workers"])
            super().__init__(*args, **kwargs)

        def submit(self, fn, payload):
            submitted_starts.append(payload[0])
            return super().submit(fn, payload)

    monkeypatch.setattr(parallel_batch, "ProcessPoolExecutor", ObservedProcessPool)
    ref = _speckle()
    n_chunks = 20
    frames = [_deform(ref, k + 1) for k in range(n_chunks)]
    p = DICParameters(method="TplMatch", subset_size=15, step_size=11,
                      search_range=18, update_reference=False, subpixel_method="parabola")
    starts_seen = []
    status_msgs = []
    window_sizes = []
    from src.i18n import tr
    preparing = [tr("計算用のプロセスを起動中（{i}/{n}）").format(i=i, n=4)
                 for i in range(1, 5)] + [tr("最初のフレームを計算中…")]
    # The memory planner bounds max_inflight=8 to workers+2=6. Every worker
    # gets a chunk at once (4), then the window grows to the bound (6).
    for start, fchunk, rchunk in iter_chunk_results(
            ref, ROI, p, iter(frames), n_procs=4, chunk=1, max_inflight=8,
            status_cb=status_msgs.append):
        assert len(fchunk) == len(rchunk) == 1
        # Before the first chunk returns, status_cb tells what is being
        # prepared; after that only pool shutdown, strictly after the last
        # chunk -- it must never fire mid-stream.
        assert status_msgs == preparing
        window_sizes.append(len(submitted_starts) - len(starts_seen))
        starts_seen.append(start)
    assert pool_workers == [4]  # must not silently take the sequential fallback
    assert submitted_starts == list(range(n_chunks))
    assert window_sizes[:3] == [4, 6, 6]
    assert max(window_sizes) == 6
    assert starts_seen == list(range(n_chunks))  # strictly increasing, no reordering
    assert status_msgs == preparing + [tr("ワーカーを終了中…")]


@pytest.mark.slow
def test_analysis_thread_results_match_fixed_reference_baseline():
    """Compare AnalysisThread u and exx with a fixed-reference baseline."""
    import os as _os
    _os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from src.gui.app_window import AnalysisThread

    ref = _speckle()
    # Use enough target frames to meet the default parallel frame-count gate.
    frames = [ref] + [_deform(ref, (k + 1) / 10) for k in range(100)]  # first frame = reference

    class _FakeLoader:
        def total_frames(self): return len(frames)
        def frames(self): return iter(frames)

    params = DICParameters(method="TplMatch", subset_size=15, step_size=11,
                           search_range=18, update_reference=False, n_workers=1,
                           subpixel_method="gaussian")
    th = AnalysisThread(_FakeLoader(), params, roi=ROI)
    th.run()  # run synchronously

    assert th.results_first_rel_idx == 1
    res = th.results
    assert len(res) == 100  # frames[1..100]
    assert all(np.any(np.isfinite(result.u)) for result in res)

    # sequential baseline (fixed reference ref=frames[0])
    e = DICEngine(params); e.set_reference_image(ref, ROI)
    try:
        seq = [e.process_frame(f) for f in frames[1:]]
    finally:
        e.close()
    for a, b in zip(res, seq):
        assert np.allclose(a.exx, b.exx, equal_nan=True)
        assert np.allclose(a.u, b.u, equal_nan=True)


def test_analysis_thread_postprocess_is_equivalent_across_execution_paths(monkeypatch):
    """Direct serial, QThread serial, and process-parallel completion all apply
    the same post-processing exactly once before reporting successful completion.
    """
    from PySide6.QtWidgets import QApplication
    from src.gui.app_window import AnalysisThread
    import src.core.parallel_batch as parallel_batch
    import src.core.static_layer as static_layer

    app = QApplication.instance() or QApplication([])
    ref = _speckle(seed=17)
    frames = [ref] + [_deform(ref, k + 1) for k in range(6)]

    class _FakeLoader:
        def total_frames(self): return len(frames)
        def frames(self): return iter(frames)

    state = {"mode": "", "parallel": False}
    repair_calls = []
    parallel_completed = []
    original_iter = parallel_batch.iter_chunk_results

    monkeypatch.setattr(
        parallel_batch, "should_use_parallel",
        lambda _params, _remaining, **_kwargs: state["parallel"],
    )
    monkeypatch.setattr(parallel_batch, "_auto_procs", lambda: 2)

    def _tracked_iter(*args, **kwargs):
        yield from original_iter(*args, **kwargs)
        parallel_completed.append(state["mode"])

    def _repair_spy(results, params, **kwargs):
        # Record the execution mode, result object, and parameters; ignore callbacks.
        repair_calls.append((state["mode"], results, params))

    monkeypatch.setattr(parallel_batch, "iter_chunk_results", _tracked_iter)
    monkeypatch.setattr(static_layer, "apply_ghost_cell_repair", _repair_spy)

    snapshots = {}
    done_events = []
    modes = (
        ("direct_serial", False, False),
        ("qthread_serial", False, True),
        ("process_parallel", True, False),
    )
    for name, use_parallel, use_qthread in modes:
        state.update(mode=name, parallel=use_parallel)
        params = DICParameters(
            method="TplMatch", subset_size=15, step_size=11,
            search_range=18, update_reference=False, n_workers=1,
            subpixel_method="gaussian",
        )
        thread = AnalysisThread(_FakeLoader(), params, roi=ROI)
        thread.analysis_done.connect(
            lambda completed, path=name: done_events.append((path, bool(completed)))
        )
        if use_qthread:
            thread.start()
            assert thread.wait(120_000)
            app.processEvents()
        else:
            thread.run()

        assert len(thread.results) == len(frames) - 1
        snapshots[name] = [
            (result.u.copy(), result.v.copy(), result.exx.copy(),
             result.eyy.copy(), result.exy.copy())
            for result in thread.results
        ]
        matching = [call for call in repair_calls if call[0] == name]
        assert len(matching) == 1
        assert matching[0][1] is thread._all_results
        assert matching[0][2] is params

    app.processEvents()
    assert done_events == [(name, True) for name, _, _ in modes]
    assert parallel_completed == ["process_parallel"]
    assert [name for name, _, _ in repair_calls] == [name for name, _, _ in modes]

    # Preserve cancellation semantics: partial results are reported as incomplete
    # and must not be altered by successful-analysis post-processing.
    state.update(mode="cancelled", parallel=False)
    cancelled = AnalysisThread(_FakeLoader(), DICParameters(), roi=ROI)
    cancelled_events = []
    cancelled.analysis_done.connect(
        lambda completed: cancelled_events.append(bool(completed))
    )
    repair_count = len(repair_calls)
    cancelled._finish_analysis(False)
    assert cancelled_events == [False]
    assert len(repair_calls) == repair_count

    baseline = snapshots["direct_serial"]
    for name in ("qthread_serial", "process_parallel"):
        assert len(snapshots[name]) == len(baseline)
        for expected, actual in zip(baseline, snapshots[name]):
            for expected_field, actual_field in zip(expected, actual):
                assert np.allclose(expected_field, actual_field, equal_nan=True)


@pytest.mark.parametrize("parallel", [False, True])
def test_analysis_thread_rejects_iterator_shorter_than_declared(
    monkeypatch, parallel,
):
    """A loader count mismatch must never become a successful project run."""
    from PySide6.QtWidgets import QApplication
    from src.gui.app_window import AnalysisThread
    from src.core.dic_engine import DICResult
    import src.core.parallel_batch as parallel_batch

    app = QApplication.instance() or QApplication([])
    ref = _speckle(seed=29)
    target = _deform(ref, 1)

    class _ShortLoader:
        def total_frames(self):
            return 3

        def frames(self):
            # Declares three frames but yields only reference + one target.
            return iter((ref, target))

    monkeypatch.setattr(
        parallel_batch,
        "should_use_parallel",
        lambda *_args, **_kwargs: parallel,
    )
    if parallel:
        zeros = np.zeros((1, 1), dtype=np.float32)
        dummy = DICResult(
            displacements=np.zeros((1, 1, 2), dtype=np.float32),
            correlation=np.ones((1, 1), dtype=np.float32),
            exx=zeros.copy(),
            eyy=zeros.copy(),
            exy=zeros.copy(),
            grid_x=zeros.copy(),
            grid_y=zeros.copy(),
            backend="test",
        )

        def _short_parallel(*_args, **_kwargs):
            yield 0, [target], [dummy]

        monkeypatch.setattr(
            parallel_batch, "iter_chunk_results", _short_parallel
        )

    params = DICParameters(
        method="TplMatch",
        subset_size=15,
        step_size=11,
        search_range=18,
        update_reference=False,
        n_workers=1,
        subpixel_method="gaussian",
    )
    thread = AnalysisThread(_ShortLoader(), params, roi=ROI)
    errors = []
    completions = []
    thread.error.connect(errors.append)
    thread.analysis_done.connect(completions.append)

    thread.run()
    app.processEvents()

    assert thread.results == []
    assert completions == []
    assert len(errors) == 1
    assert "解析画像の数が予定と一致しない" in errors[0]


@pytest.mark.parametrize("parallel", [False, True])
def test_analysis_thread_keeps_naturally_decoded_video_prefix(
    monkeypatch, parallel,
):
    """Accept a one-frame shortfall when the loader marks its count as estimated."""

    from PySide6.QtWidgets import QApplication
    from src.gui.app_window import AnalysisThread
    from src.core.dic_engine import DICResult
    import src.core.parallel_batch as parallel_batch

    app = QApplication.instance() or QApplication([])
    ref = _speckle(seed=37)
    target = _deform(ref, 1)

    class _EstimatedVideoLoader:
        frame_count_is_exact = False

        def total_frames(self):
            return 3

        def frames(self):
            # Container metadata advertises three frames, while the decoder
            # reaches its natural end after reference + one target.
            return iter((ref, target))

    monkeypatch.setattr(
        parallel_batch,
        "should_use_parallel",
        lambda *_args, **_kwargs: parallel,
    )
    if parallel:
        zeros = np.zeros((1, 1), dtype=np.float32)
        dummy = DICResult(
            displacements=np.zeros((1, 1, 2), dtype=np.float32),
            correlation=np.ones((1, 1), dtype=np.float32),
            exx=zeros.copy(),
            eyy=zeros.copy(),
            exy=zeros.copy(),
            grid_x=zeros.copy(),
            grid_y=zeros.copy(),
            backend="test",
        )

        def _short_parallel(*_args, **_kwargs):
            yield 0, [target], [dummy]

        monkeypatch.setattr(
            parallel_batch, "iter_chunk_results", _short_parallel
        )

    params = DICParameters(
        method="TplMatch",
        subset_size=15,
        step_size=11,
        search_range=18,
        update_reference=False,
        n_workers=1,
        subpixel_method="gaussian",
    )
    thread = AnalysisThread(_EstimatedVideoLoader(), params, roi=ROI)
    errors = []
    completions = []
    thread.error.connect(errors.append)
    thread.analysis_done.connect(completions.append)

    thread.run()
    app.processEvents()

    assert len(thread.results) == 1
    assert errors == []
    assert completions == [True]
    assert thread.execution_meta["processed_frames"] == 1
    assert thread.execution_meta["frame_count"] == 2
    assert thread.execution_meta["frame_count_is_estimate"] is True
    assert thread.execution_meta["frame_count_shortfall"] == 1
    assert thread.execution_meta["partial_results_published"] is True
    assert "最終フレーム番号" in thread.execution_meta["frame_count_warning"]


def test_analysis_thread_accepts_large_estimated_video_shortfall():
    """A nonempty decoded prefix survives a larger estimated-count shortfall."""

    from src.gui.app_window import AnalysisThread

    class _EstimatedVideoLoader:
        frame_count_is_exact = False

    thread = AnalysisThread(_EstimatedVideoLoader(), DICParameters(), roi=ROI)
    thread._all_results.append(object())

    assert thread._accept_completed_frame_count(3) is True
    assert thread.execution_meta["completed"] is True
    assert thread.execution_meta["frame_count_shortfall"] == 2
    assert thread.execution_meta["partial_results_published"] is True
    assert "2枚少なく" in thread.execution_meta["frame_count_warning"]


def test_analysis_thread_accepts_large_gpu_video_shortfall(monkeypatch):
    """Publish a GPU result prefix with a two-frame shortfall and warning."""

    from types import SimpleNamespace

    from PySide6.QtWidgets import QApplication

    from src.core.dic_engine import DICResult
    from src.core.gpu_execution import GPUExecutionPlan
    from src.gui.app_window import AnalysisThread

    app = QApplication.instance() or QApplication([])
    ref = _speckle(seed=39)
    target = _deform(ref, 1)
    zeros = np.zeros((1, 1), dtype=np.float32)
    result = DICResult(
        displacements=np.zeros((1, 1, 2), dtype=np.float32),
        correlation=np.ones((1, 1), dtype=np.float32),
        exx=zeros.copy(),
        eyy=zeros.copy(),
        exy=zeros.copy(),
        grid_x=zeros.copy(),
        grid_y=zeros.copy(),
        backend="test-gpu",
    )

    class _EstimatedVideoLoader:
        frame_count_is_exact = False

        def total_frames(self):
            return 4

        def frames(self):
            return iter((ref, target))

    plan = GPUExecutionPlan(
        requested_mode="auto",
        backend="gpu",
        reason="ready",
        reason_code="gpu_preflight_ready",
        frame_count=3,
    )
    monkeypatch.setattr(
        "src.core.gpu_execution.plan_gpu_execution",
        lambda *_args, **_kwargs: plan,
    )
    monkeypatch.setattr(
        "src.core.gpu_execution.execute_frame_sequence",
        lambda *_args, **_kwargs: SimpleNamespace(
            results=[result],
            execution_meta={
                "actual_backend": "gpu",
                "completed": True,
                "processed_frames": 1,
            },
        ),
    )

    thread = AnalysisThread(
        _EstimatedVideoLoader(), DICParameters(), roi=ROI,
    )
    errors = []
    completions = []
    thread.error.connect(errors.append)
    thread.analysis_done.connect(completions.append)

    thread.run()
    app.processEvents()

    assert len(thread.results) == 1
    assert completions == [True]
    assert errors == []
    assert thread.execution_meta["completed"] is True
    assert thread.execution_meta["processed_frames"] == 1
    assert thread.execution_meta["frame_count_shortfall"] == 2
    assert thread.execution_meta["partial_results_published"] is True
    assert "2枚少なく" in thread.execution_meta["frame_count_warning"]


def test_analysis_thread_discards_prefix_after_unexpected_cpu_failure(
    monkeypatch,
):
    from PySide6.QtWidgets import QApplication
    import src.gui.app_window as app_window
    from src.core.dic_engine import DICResult

    app = QApplication.instance() or QApplication([])
    ref = _speckle(seed=41)
    frames = (ref, _deform(ref, 1), _deform(ref, 2))
    zeros = np.zeros((1, 1), dtype=np.float32)
    first_result = DICResult(
        displacements=np.zeros((1, 1, 2), dtype=np.float32),
        correlation=np.ones((1, 1), dtype=np.float32),
        exx=zeros.copy(), eyy=zeros.copy(), exy=zeros.copy(),
        grid_x=zeros.copy(), grid_y=zeros.copy(), backend="test",
    )

    class FakeLoader:
        def total_frames(self):
            return len(frames)

        def frames(self):
            return iter(frames)

    class FailingEngine:
        def __init__(self, _params, **kwargs):
            assert kwargs == {}
            self.calls = 0

        def set_reference_image(self, _reference, _roi):
            pass

        def process_frame(self, _frame):
            self.calls += 1
            if self.calls == 1:
                return first_result
            raise RuntimeError("injected CPU failure")

        def close(self):
            pass

    monkeypatch.setattr(app_window, "DICEngine", FailingEngine)
    monkeypatch.setattr(
        "src.core.parallel_batch.should_use_parallel",
        lambda *_args, **_kwargs: False,
    )
    thread = app_window.AnalysisThread(FakeLoader(), DICParameters(), roi=ROI)
    errors = []
    thread.error.connect(errors.append)

    thread.run()
    app.processEvents()

    assert len(errors) == 1
    assert "解析を完了できませんでした" in errors[0]
    assert "入力データと解析設定を確認" in errors[0]
    assert "injected CPU failure" not in errors[0]
    assert thread.results == []
    assert thread.execution_meta["completed"] is False
    assert thread.execution_meta["processed_frames"] == 0


@pytest.fixture(autouse=True)
def _observe_required_process_pools(request, monkeypatch):
    selected = ("test_parallel_matches_sequential", "test_parallel_preserves_order",
                "test_streamed_indices_cover_frames", "test_analysis_thread_results_match_fixed")
    if not request.node.name.startswith(selected):
        yield
        return
    from src.core import hardware, parallel_batch
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 8 * 1024**3)
    monkeypatch.setattr(parallel_batch.os, "cpu_count", lambda: 8)
    pools = []
    original = parallel_batch.ProcessPoolExecutor
    def observed_pool(*args, **kwargs):
        pools.append(kwargs.get("max_workers"))
        return original(*args, **kwargs)
    monkeypatch.setattr(parallel_batch, "ProcessPoolExecutor", observed_pool)
    yield
    assert pools, "a process-parallel test silently used the sequential fallback"


def _preparing_statuses(planned, chunks):
    """Status lines before the first chunk: one per started worker, then computing."""
    from src.i18n import tr
    return [tr("計算用のプロセスを起動中（{i}/{n}）").format(i=i, n=planned)
            for i in range(1, min(planned, chunks) + 1)] + [tr("最初のフレームを計算中…")]


def test_frames_finished_out_of_order_are_reported_before_the_chunk(monkeypatch):
    """Workers count finished frames; the caller hears it while it waits."""
    from concurrent.futures import TimeoutError as FutureTimeout
    from src.core import hardware, parallel_batch

    counters = []
    events = []

    class Future:
        def __init__(self, payload):
            self.start, self.frames = payload
            self.waits = 0

        def result(self, timeout=None):
            if self.waits < len(self.frames):
                # A worker finishes one more frame of this chunk per wait.
                self.waits += 1
                with counters[0].get_lock():
                    counters[0].value += 1
                raise FutureTimeout()
            return self.start, [None] * len(self.frames)

        def done(self):
            return False

        def cancel(self):
            return True

    class Executor:
        def __init__(self, *, max_workers, initializer, initargs):
            counters.append(initargs[4])

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def submit(self, _function, payload):
            return Future(payload)

    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    monkeypatch.setattr(parallel_batch, "ProcessPoolExecutor", Executor)
    frame = np.zeros((64, 64), dtype=np.float32)
    params = DICParameters(method="TplMatch", subset_size=9, step_size=5,
                           search_range=4, subpixel_method="parabola")
    for start, frames, _results in parallel_batch.iter_chunk_results(
            frame, (8, 8, 40, 40), params, iter([frame] * 12), n_procs=2,
            chunk=3, frames_done_cb=lambda done: events.append(("done", done))):
        events.append(("chunk", start + len(frames)))
    done = [value for kind, value in events if kind == "done"]
    assert done == sorted(done) and len(set(done)) == len(done)
    assert done[-1] == 12
    # The first chunk (3 frames) is announced frame by frame before it arrives.
    assert events[:4] == [("done", 1), ("done", 2), ("done", 3), ("chunk", 3)]


def test_frames_finished_while_workers_start_are_reported_between_starts(monkeypatch):
    """A slow worker start must not hide frames the running workers finished."""
    from src.core import hardware, parallel_batch
    from src.i18n import tr

    counters = []
    statuses = []
    done = []

    class Future:
        def __init__(self, payload):
            self.start, self.frames = payload

        def result(self, timeout=None):
            return self.start, [None] * len(self.frames)

    class Executor:
        def __init__(self, *, max_workers, initializer, initargs):
            counters.append(initargs[4])

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def submit(self, _function, payload):
            # By the time the next worker has started, a running one has
            # finished another frame.
            with counters[0].get_lock():
                counters[0].value += 1
            return Future(payload)

    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    monkeypatch.setattr(parallel_batch, "ProcessPoolExecutor", Executor)
    frame = np.zeros((64, 64), dtype=np.float32)
    params = DICParameters(method="TplMatch", subset_size=9, step_size=5,
                           search_range=4, subpixel_method="parabola")
    list(parallel_batch.iter_chunk_results(
        frame, (8, 8, 40, 40), params, iter([frame] * 12), n_procs=3, chunk=2,
        status_cb=statuses.append, frames_done_cb=done.append))
    assert done[:3] == [1, 2, 3]
    # Only the first start is announced; afterwards the frame count speaks,
    # and "computing the first frame" is not shown once frames are done.
    assert statuses == [tr("計算用のプロセスを起動中（{i}/{n}）").format(i=1, n=3),
                        tr("ワーカーを終了中…")]


def _run_frame_memory_case(
        monkeypatch, *, available_gib=8, frame_dtype=np.float32,
        reference_dtype=None, channels=1, frame_count=40,
        n_procs=21, max_inflight=None, plan_cb=None):
    """Exercise the production memory plan without creating child processes."""
    from src.core import hardware, parallel_batch

    pool_workers = []
    statuses = []
    reported_plans = []

    def record_plan(info):
        reported_plans.append(info)
        plan_cb(info)

    class Future:
        def __init__(self, payload):
            self.start, self.frames = payload

        def result(self, timeout=None):
            return self.start, [None] * len(self.frames)

    class Executor:
        def __init__(self, *, max_workers, initializer, initargs):
            if plan_cb is not None:
                assert len(reported_plans) == 1
            pool_workers.append(max_workers)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def submit(self, _function, payload):
            return Future(payload)

    class Engine:
        def __init__(self, _params):
            pass

        def set_reference_image(self, _reference, _roi):
            pass

        def process_frame(self, _frame):
            if plan_cb is not None:
                assert len(reported_plans) == 1
            return None

        def close(self):
            pass

    monkeypatch.setattr(hardware, "available_memory_bytes",
                        lambda: int(available_gib * 1024 ** 3))
    monkeypatch.setattr(parallel_batch, "ProcessPoolExecutor", Executor)
    monkeypatch.setattr(parallel_batch, "DICEngine", Engine)
    shape = (800, 1280) if channels == 1 else (800, 1280, channels)
    frame = np.zeros(shape, dtype=frame_dtype)
    reference = np.zeros(
        shape, dtype=frame_dtype if reference_dtype is None else reference_dtype)
    params = DICParameters(
        method="TplMatch", subset_size=9, step_size=5, search_range=45,
        subpixel_method="icgn", icgn_interp="bspline5")
    chunks = list(parallel_batch.iter_chunk_results(
        reference, (90, 270, 1100, 450), params,
        iter([frame] * frame_count), n_procs=n_procs,
        max_inflight=max_inflight, status_cb=statuses.append,
        plan_cb=record_plan if plan_cb is not None else None))
    # Taking a frame for sizing must not remove it from the input stream.
    indices = [start + index for start, frames, _results in chunks
               for index in range(len(frames))]
    assert indices == list(range(frame_count))
    assert all(item is frame for _start, frames, _results in chunks for item in frames)
    return pool_workers, statuses, chunks


def test_plan_native_gray_float32_matches_uint8_plan(monkeypatch):
    for dtype in (np.float32, np.uint8):
        workers, _statuses, _chunks = _run_frame_memory_case(
            monkeypatch, frame_dtype=dtype)
        assert workers == [6]


def test_plan_native_gray_float32_16gib(monkeypatch):
    workers, _statuses, _chunks = _run_frame_memory_case(
        monkeypatch, available_gib=16)
    assert workers == [13]


def test_plan_uint8_bgr_unchanged(monkeypatch):
    workers, _statuses, _chunks = _run_frame_memory_case(
        monkeypatch, frame_dtype=np.uint8, channels=3)
    assert workers == [6]


def test_plan_uint8_with_float32_reference_unchanged(monkeypatch):
    workers, _statuses, _chunks = _run_frame_memory_case(
        monkeypatch, frame_dtype=np.uint8, reference_dtype=np.float32)
    assert workers == [4]


def test_plan_native_float32_bgr_uses_real_size(monkeypatch):
    workers, _statuses, _chunks = _run_frame_memory_case(monkeypatch, channels=3)
    assert workers == [5]


def test_no_frames_returns_without_pool(monkeypatch):
    workers, statuses, chunks = _run_frame_memory_case(monkeypatch, frame_count=0)
    assert workers == []
    assert statuses == []
    assert chunks == []


def test_plan_callback_reports_memory_reduction(monkeypatch):
    from src.core.parallel_batch import worker_reduction_message

    plans = []
    workers, statuses, _chunks = _run_frame_memory_case(monkeypatch, plan_cb=plans.append)
    assert workers == [6]
    assert len(plans) == 1
    assert plans[0] == {
        **plans[0], "schema_version": 1, "requested_workers": 21,
        "planned_workers": 6, "reduction_reason": "memory", "frame_bytes": 4096000,
        "frame_dtype": "float32", "mode": "process", "fallback_to_sequential": False,
        "available_bytes": 8 * 1024 ** 3,
    }
    from src.i18n import tr
    # The reduction stays in the plan (and the log); the status line tells
    # what is being prepared instead (40 frames of chunk 8 start 5 workers).
    assert statuses == _preparing_statuses(6, 5) + [tr("ワーカーを終了中…")]
    assert worker_reduction_message(plans[0]) == tr(
        "メモリの空きに合わせ、並列数を {requested} から {workers} に減らします。\n"
        "ほかのアプリを閉じて解析し直すと速くなる場合があります。"
    ).format(requested=21, workers=6)
    assert worker_reduction_message(plans[0]) not in statuses
    assert worker_reduction_message({"reduction_reason": "pool_failed"}) == tr(
        "並列での解析に失敗したため、最初から1枚ずつ解析し直します。"
    )


def test_plan_callback_no_reduction(monkeypatch):
    from src.i18n import tr

    plans = []
    workers, statuses, _chunks = _run_frame_memory_case(
        monkeypatch, available_gib=64, plan_cb=plans.append)
    assert workers == [21]
    assert len(plans) == 1
    assert plans[0]["planned_workers"] == 21
    assert plans[0]["reduction_reason"] == "none"
    assert statuses == _preparing_statuses(21, 5) + [tr("ワーカーを終了中…")]


def test_plan_callback_requested_one(monkeypatch):
    from src.i18n import tr

    plans = []
    workers, statuses, _chunks = _run_frame_memory_case(
        monkeypatch, n_procs=1, plan_cb=plans.append)
    assert workers == []
    assert len(plans) == 1
    assert plans[0]["planned_workers"] == 1
    assert plans[0]["reduction_reason"] == "none"
    assert plans[0]["mode"] == "sequential"
    assert statuses == [tr("最初のフレームを計算中…")]


def test_plan_callback_inflight_limit_is_not_memory(monkeypatch):
    plans = []
    workers, _statuses, _chunks = _run_frame_memory_case(
        monkeypatch, max_inflight=3, plan_cb=plans.append)
    assert workers == [3]
    assert len(plans) == 1
    assert plans[0]["requested_workers"] == 3
    assert plans[0]["planned_workers"] == 3
    assert plans[0]["reduction_reason"] == "none"


@pytest.mark.parametrize("platform,available_gib,planned,reason", [
    ("nt", 69.625, 60, "memory"),
    ("nt", 70.75, 61, "none"),
    ("nt", 71.9375, 61, "none"),
    ("nt", 73.0625, 61, "none"),
    ("nt", 74.1875, 61, "none"),
    ("posix", 71.9375, 62, "memory"),
])
def test_worker_reduction_uses_platform_capped_counts(
        monkeypatch, platform, available_gib, planned, reason):
    from types import SimpleNamespace
    from src.core import parallel_batch
    from src.i18n import tr

    # Replace only this module's view of the platform, not the shared os module.
    monkeypatch.setattr(parallel_batch, "os", SimpleNamespace(name=platform))
    plans = []
    workers, statuses, _chunks = _run_frame_memory_case(
        monkeypatch, available_gib=available_gib, n_procs=64, plan_cb=plans.append)
    assert workers == [planned]
    assert len(plans) == 1
    assert plans[0]["requested_workers"] == (61 if platform == "nt" else 64)
    assert plans[0]["planned_workers"] == planned
    assert plans[0]["reduction_reason"] == reason
    if reason == "none":
        assert parallel_batch.worker_reduction_message(plans[0]) == ""
    else:
        assert parallel_batch.worker_reduction_message(plans[0])
    # Either way the screen shows the preparation, not the reduction.
    assert statuses == _preparing_statuses(planned, 5) + [tr("ワーカーを終了中…")]


def test_empty_iterator_does_not_report_a_plan(monkeypatch):
    plans = []
    _run_frame_memory_case(monkeypatch, frame_count=0, plan_cb=plans.append)
    assert plans == []


def _thread_parallel_record_case(monkeypatch, *, fail_pool=False):
    from src.core import hardware, parallel_batch
    from src.gui.app_window import AnalysisThread

    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 1024 ** 3)
    monkeypatch.setattr(parallel_batch, "_auto_procs", lambda: 4)
    ref = _speckle()
    frames = [ref] + [_deform(ref, (k + 1) / 10) for k in range(100)]

    class Loader:
        def total_frames(self):
            return len(frames)

        def frames(self):
            return iter(frames)

    if fail_pool:
        def failed_pool(*_args, plan_cb=None, **_kwargs):
            plan_cb({"schema_version": 1, "mode": "process", "requested_workers": 4,
                     "planned_workers": 4, "reduction_reason": "none",
                     "fallback_to_sequential": False})
            raise RuntimeError("injected process pool failure")
        monkeypatch.setattr(parallel_batch, "iter_chunk_results", failed_pool)
    params = DICParameters(method="TplMatch", subset_size=15, step_size=11,
                           search_range=18, n_workers=1, subpixel_method="gaussian")
    thread = AnalysisThread(Loader(), params, roi=ROI)
    plans, statuses, errors = [], [], []
    thread.cpu_parallel_planned.connect(plans.append)
    thread.status.connect(statuses.append)
    thread.error.connect(errors.append)
    thread.run()
    assert errors == []
    assert len(thread.results) == 100
    engine = DICEngine(params)
    try:
        engine.set_reference_image(ref, ROI)
        for actual, frame in zip(thread.results, frames[1:]):
            expected = engine.process_frame(frame)
            np.testing.assert_allclose(actual.displacements, expected.displacements,
                                       equal_nan=True, rtol=0, atol=0)
            np.testing.assert_allclose(actual.exx, expected.exx, equal_nan=True, rtol=0, atol=0)
    finally:
        engine.close()
    return thread, plans, statuses


def test_analysis_thread_records_cpu_parallel_plan(monkeypatch, app):
    thread, plans, _statuses = _thread_parallel_record_case(monkeypatch)
    assert len(plans) == 1
    assert thread.execution_meta["cpu_parallel"] == plans[0]
    assert plans[0]["requested_workers"] == 4
    assert plans[0]["planned_workers"] == 1
    assert plans[0]["reduction_reason"] == "memory"


def test_analysis_thread_reports_pool_failure(monkeypatch, app):
    from src.core.parallel_batch import worker_reduction_message

    thread, plans, statuses = _thread_parallel_record_case(monkeypatch, fail_pool=True)
    assert len(plans) == 2
    info = thread.execution_meta["cpu_parallel"]
    assert info == plans[-1]
    assert info["fallback_to_sequential"] is True
    assert info["reduction_reason"] == "pool_failed"
    assert info["mode"] == "sequential"
    assert info["planned_workers"] == 1
    assert worker_reduction_message(info) in statuses


def _thread_gpu_parallel_retry_case(
        monkeypatch, *, gpu_fails=True, pool_mode="failed", requested_mode="auto",
        decoded_targets=6):
    """Exercise real retry orchestration with deterministic engines, without CUDA."""
    import sys
    from types import SimpleNamespace
    from src.core import gpu_execution, parallel_batch
    from src.core.dic_engine import DICResult
    from src.gui.app_window import AnalysisThread

    events, plans, statuses, errors, completions = [], [], [], [], []
    frames = [np.full((256, 256), k, np.uint8) for k in range(decoded_targets + 1)]
    initial_plan = {
        "schema_version": 1, "mode": "process", "requested_workers": 4,
        "planned_workers": 3, "chunk": 8, "max_inflight": 3,
        "reduction_reason": "memory", "available_bytes": 16 * 1024 ** 3,
        "budget_bytes": 8 * 1024 ** 3, "estimated_bytes": 1024 ** 3,
        "frame_bytes": 256 * 256 * 4, "frame_dtype": "uint8",
        "fallback_to_sequential": False,
    }

    class Loader:
        frame_count_is_exact = True

        def total_frames(self):
            return 7

        def frames(self):
            return iter(frames)

    def result(frame, backend):
        zero = np.zeros((1, 1), dtype=np.float32)
        return DICResult(
            np.full((1, 1, 2), int(frame[0, 0]), np.float32),
            np.ones((1, 1), np.float32), zero.copy(), zero.copy(), zero.copy(),
            zero.copy(), zero.copy(), backend=backend)

    class Engine:
        def __init__(self, backend):
            self.backend = backend
            events.append((backend + "_init", None))

        def set_reference_image(self, reference, roi):
            pass

        def process_frame(self, frame):
            value = int(frame[0, 0])
            events.append((self.backend + "_frame", value))
            if self.backend == "gpu" and gpu_fails and value == 2:
                raise RuntimeError("injected GPU processing failure")
            return result(frame, self.backend)

        def close(self):
            pass

    def parallel_retry(_reference, _roi, _params, frame_iter, *, plan_cb, **_kwargs):
        events.append(("parallel_start", None))
        plan_cb(initial_plan)
        if pool_mode == "cancelled":
            raise gpu_execution.GPUExecutionCancelledError("cancelled")
        if pool_mode in ("stopped_return", "stopped_error"):
            thread.stop()
            if pool_mode == "stopped_error":
                raise OSError("pool failed while cancellation was pending")
            return
        if pool_mode == "failed":
            raise OSError("injected process pool startup failure")
        for index, frame in enumerate(frame_iter):
            yield index, [frame], [result(frame, "parallel")]
            if pool_mode == "partial_failure":
                raise OSError("injected process pool failure after one result")
            if pool_mode == "short":
                return

    params = DICParameters(
        subset_size=21, step_size=20, search_range=12, subpixel_method="parabola",
        update_reference=False, extra={"gpu_execution": {
            "schema_version": 1, "mode": requested_mode, "numerical_mode": "fast",
            "fused_threads": 512, "auto_min_point_frames": 0}})
    plan = gpu_execution.GPUExecutionPlan(
        requested_mode, "gpu", "test preflight ready", "gpu_preflight_ready", 6,
        runtime_python=sys.executable)
    execute = gpu_execution.execute_frame_sequence

    def execute_with_engines(*args, **kwargs):
        return execute(
            *args, **kwargs, engine_factory=lambda _params: Engine("cpu"),
            gpu_engine_factory=lambda *_args, **_kwargs: Engine("gpu"))

    monkeypatch.setattr(gpu_execution, "plan_gpu_execution", lambda *a, **k: plan)
    monkeypatch.setattr(gpu_execution, "execute_frame_sequence", execute_with_engines)
    monkeypatch.setattr(parallel_batch, "should_use_parallel", lambda *a, **k: True)
    monkeypatch.setattr(parallel_batch, "iter_chunk_results", parallel_retry)
    thread = AnalysisThread(Loader(), params)

    def record_plan(info):
        plans.append(dict(info))
        events.append(("plan", dict(info)))

    def record_status(message):
        statuses.append(message)
        events.append(("status", message))

    thread.cpu_parallel_planned.connect(record_plan)
    thread.status.connect(record_status)
    thread.error.connect(errors.append)
    thread.analysis_done.connect(completions.append)
    thread.run()
    return SimpleNamespace(
        thread=thread, events=events, plans=plans, statuses=statuses, errors=errors,
        completions=completions, initial_plan=initial_plan)


@pytest.mark.parametrize("pool_mode", ["failed", "partial_failure"])
def test_gpu_retry_pool_failure_records_sequential_before_restart(monkeypatch, app, pool_mode):
    from src.core.parallel_batch import worker_reduction_message

    case = _thread_gpu_parallel_retry_case(monkeypatch, pool_mode=pool_mode)
    assert case.errors == []
    assert case.completions == [True]
    assert len(case.plans) == 2
    expected = {**case.initial_plan, "mode": "sequential", "planned_workers": 1,
                "reduction_reason": "pool_failed", "fallback_to_sequential": True}
    assert len(expected) == 13
    assert case.plans == [case.initial_plan, expected]
    assert case.thread.execution_meta["cpu_parallel"] == expected
    assert case.thread.execution_meta["actual_backend"] == "cpu"
    assert case.thread.execution_meta["cpu_fallback"] is True
    assert case.thread.execution_meta["cpu_parallel_retry_failure_type"] == "OSError"
    assert case.thread.execution_meta["discarded_gpu_frames"] == 1
    message = worker_reduction_message(expected)
    assert case.events.index(("status", message)) < case.events.index(("cpu_init", None))
    assert case.events.index(("plan", expected)) < case.events.index(("cpu_init", None))
    assert [value for kind, value in case.events if kind == "cpu_frame"] == list(range(1, 7))
    assert [r.backend for r in case.thread.results] == ["cpu"] * 6
    assert [int(r.displacements[0, 0, 0]) for r in case.thread.results] == list(range(1, 7))


@pytest.mark.parametrize("gpu_fails", [False, True])
def test_gpu_or_parallel_retry_success_has_no_pool_failure_notice(monkeypatch, app, gpu_fails):
    case = _thread_gpu_parallel_retry_case(monkeypatch, gpu_fails=gpu_fails, pool_mode="success")
    assert case.errors == []
    assert case.completions == [True]
    assert len(case.thread.results) == 6
    assert case.plans == ([case.initial_plan] if gpu_fails else [])
    assert ("cpu_init", None) not in case.events
    assert not any(p["fallback_to_sequential"] for p in case.plans)
    assert "cpu_parallel_retry_failure_type" not in case.thread.execution_meta
    if gpu_fails:
        assert case.thread.execution_meta["cpu_parallel"] == case.initial_plan


@pytest.mark.parametrize("pool_mode", ["cancelled", "stopped_return", "stopped_error"])
def test_gpu_parallel_retry_cancel_has_no_pool_failure_notice(monkeypatch, app, pool_mode):
    from src.core.parallel_batch import worker_reduction_message

    case = _thread_gpu_parallel_retry_case(monkeypatch, pool_mode=pool_mode)
    assert case.errors == []
    assert case.completions == [False]
    assert case.thread.results == []
    assert case.plans == [case.initial_plan]
    assert ("cpu_init", None) not in case.events
    failure = {**case.initial_plan, "reduction_reason": "pool_failed"}
    assert worker_reduction_message(failure) not in case.statuses


@pytest.mark.parametrize("requested_mode", ["auto", "required"])
def test_gpu_input_shortfall_does_not_start_cpu_retry(monkeypatch, app, requested_mode):
    case = _thread_gpu_parallel_retry_case(
        monkeypatch, gpu_fails=False, requested_mode=requested_mode, decoded_targets=1)
    assert case.completions == []
    assert len(case.errors) == 1
    assert "解析画像の数が予定と一致しない" in case.errors[0]
    assert case.thread.results == []
    assert case.plans == []
    assert ("parallel_start", None) not in case.events
    assert ("cpu_init", None) not in case.events


def test_gpu_parallel_retry_shortfall_is_not_a_pool_failure(monkeypatch, app):
    case = _thread_gpu_parallel_retry_case(monkeypatch, pool_mode="short")
    assert case.completions == []
    assert len(case.errors) == 1
    assert case.thread.results == []
    assert case.plans == [case.initial_plan]
    assert ("cpu_init", None) not in case.events


def test_real_truncated_video_keeps_the_decoded_prefix(tmp_path, app):
    from src.core.io_handler import ImageLoader
    from src.gui.app_window import AnalysisThread

    video = tmp_path / "truncated.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (64, 48))
    if not writer.isOpened():
        writer.release()
        pytest.skip("MJPG VideoWriter is unavailable")
    rng = np.random.default_rng(48)
    try:
        for _ in range(40):
            frame = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    if not video.is_file() or video.stat().st_size == 0:
        pytest.skip("MJPG VideoWriter produced no file")
    os.truncate(video, os.path.getsize(video) // 2)
    loader = ImageLoader.from_video(str(video))
    try:
        thread = AnalysisThread(loader, DICParameters(subset_size=15, step_size=8,
                                                     search_range=6), roi=None)
        errors = []
        thread.error.connect(errors.append)
        thread.run()
        app.processEvents()
        assert 1 <= len(thread.results) < loader.total_frames() - 1
        assert thread.execution_meta["frame_count_shortfall"] >= 2
        assert thread.execution_meta["partial_results_published"] is True
        assert thread.execution_meta["completed"] is True
        assert errors == []
    finally:
        loader.close()


def test_zero_results_video_is_still_rejected(app, monkeypatch):
    from src import i18n
    from src.gui.app_window import AnalysisThread

    monkeypatch.setattr(i18n, "_LANG", "ja")

    class ReferenceOnlyVideo:
        frame_count_is_exact = False

        def total_frames(self):
            return 3

        def frames(self):
            return iter((_speckle(seed=49),))

    thread = AnalysisThread(ReferenceOnlyVideo(), DICParameters(), roi=None)
    errors = []
    thread.error.connect(errors.append)
    thread.run()
    app.processEvents()
    assert errors == [i18n.tr("解析画像の数が予定と一致しないため、結果を確定できません。")]
    assert thread.results == []
