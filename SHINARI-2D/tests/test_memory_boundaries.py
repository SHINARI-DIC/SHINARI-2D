"""Check memory-planner decisions, cache fallback, and TIFF page decoding.
Memory reports, executor actions, and allocation failures are replaced in selected
tests; small synthetic images and TIFF files exercise result and page contracts.
"""
from concurrent.futures import TimeoutError

import numpy as np
import pytest
import tifffile

from src.core import hardware, io_handler, parallel_batch
from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend
from src.core.io_handler import ImageLoader
from src.i18n import tr


def _frames():
    rng = np.random.default_rng(631)
    image = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    return image, [image.copy(), np.roll(image, 1, axis=1)]


def _params(**kwargs):
    return DICParameters(subset_size=15, step_size=8, search_range=3,
                         n_workers=1, **kwargs)


@pytest.mark.parametrize("available", [0, 256 * 1024 ** 2, 1024 ** 3])
def test_selected_memory_reports_use_in_process_frame_analysis(monkeypatch, available):
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: available)
    monkeypatch.setattr(parallel_batch, "ProcessPoolExecutor",
                        lambda **kw: pytest.fail("must run in process without spawning"))
    ref, frames = _frames()
    params = _params()
    engine = DICEngine(params)
    try:
        engine.set_reference_image(ref)
        expected = [engine.process_frame(frame) for frame in frames]
    finally:
        engine.close()
    status_messages = []
    plans = []
    actual = list(parallel_batch.iter_chunk_results(
        ref, None, params, iter(frames), n_procs=64, chunk=8,
        status_cb=status_messages.append, plan_cb=plans.append,
    ))
    # The screen tells what is being computed; the reason for running one
    # frame at a time stays in the plan (and the log).
    assert status_messages == [tr("最初のフレームを計算中…")]
    assert plans[0]["planned_workers"] == 1
    assert plans[0]["reduction_reason"] == ("memory_unknown" if available == 0 else "memory")
    assert [start for start, _frames, _results in actual] == [0, 1]
    for (_, frame_chunk, result_chunk), result in zip(actual, expected):
        assert len(frame_chunk) == len(result_chunk) == 1
        np.testing.assert_allclose(result_chunk[0].displacements, result.displacements,
                                   equal_nan=True, rtol=0, atol=0)


def test_memory_plan_reduces_workers_and_chunk_for_large_frame_estimates(monkeypatch):
    # Arithmetic only: no 8192-pixel frame is allocated by this test.
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    small = hardware.plan_frame_memory(
        frame_bytes=64 * 64 * 4, pixels=64 * 64, grid_points=49,
        requested_workers=64, chunk=8, max_inflight=100000,
    )
    large = hardware.plan_frame_memory(
        frame_bytes=8192 * 8192 * 4, pixels=8192 * 8192,
        grid_points=166464, requested_workers=64, chunk=8, max_inflight=100000,
    )
    assert 2 <= small.workers < 64
    assert large.workers < small.workers
    assert large.chunk < 8
    assert small.estimated_bytes <= small.budget_bytes
    assert large.estimated_bytes <= large.budget_bytes
    assert small.max_inflight <= small.workers + 2


def test_timeout_wait_observes_cancel_and_requests_executor_termination(monkeypatch):
    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 64 * 1024 ** 3)
    events = []

    class Future:
        def result(self, timeout=None):
            assert timeout == 0.2
            events.append("wait")
            raise TimeoutError()

        def done(self):
            return False

        def cancel(self):
            events.append("cancel")

    class Executor:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, *args):
            return Future()

        def terminate_workers(self):
            events.append("terminated")

    monkeypatch.setattr(parallel_batch, "ProcessPoolExecutor", Executor)
    ref, frames = _frames()
    yielded = list(parallel_batch.iter_chunk_results(
        ref, None, _params(), iter(frames), n_procs=2, chunk=1,
        is_cancelled=lambda: "wait" in events,
        status_cb=lambda text: events.append("status"),
    ))
    assert yielded == []
    assert events.count("wait") == 1
    assert events.index("status") < events.index("terminated")


def test_icgn_without_reference_cache_matches_cached_results(monkeypatch):
    ref, frames = _frames()
    params = _params(subpixel_method="icgn")
    runs = []
    for limit in (256 * 1024 ** 2, 0):
        monkeypatch.setattr(hardware, "icgn_reference_cache_limit_bytes", lambda: limit)
        engine = DICEngine(params)
        try:
            engine.set_reference_image(ref)
            outputs = [engine.process_frame(frame) for frame in frames]
            held = engine._backend._icgn_precomp
            assert (held is not None) == bool(limit)
            runs.append(outputs)
        finally:
            engine.close()
    for cached, uncached in zip(*runs):
        for name in ("displacements", "correlation", "exx", "eyy", "exy",
                     "grid_x", "grid_y", "inplane_jacobian"):
            np.testing.assert_allclose(getattr(cached, name), getattr(uncached, name),
                                       equal_nan=True, rtol=0, atol=0)


def _inject_tiff_pages(monkeypatch, exception):
    monkeypatch.setattr(io_handler, "_use_tifffile_streaming", lambda: True)
    pages = [np.full((8, 8), index, np.uint8) for index in range(5)]

    class Page:
        def __init__(self, index):
            self.index = index

        def asarray(self):
            if self.index == 2:
                raise exception("injected page failure")
            return pages[self.index]

    class Tiff:
        def __init__(self, *args):
            self.pages = [Page(index) for index in range(5)]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(io_handler._tifffile, "TiffFile", Tiff)
    return pages


def test_icgn_cache_allocation_failure_disables_cache_and_continues(monkeypatch):
    ref, _ = _frames()
    params = _params(subpixel_method="icgn")
    original = OpenCVBackend._icgn_precompute
    calls = 0

    def failing_cache(*args):
        nonlocal calls
        calls += 1
        # Several retained tuples exist before the simulated exhaustion.
        if calls == 4:
            raise MemoryError("injected optional-cache allocation failure")
        return original(*args)

    monkeypatch.setattr(hardware, "icgn_reference_cache_limit_bytes", lambda: 256 * 1024 ** 2)
    monkeypatch.setattr(OpenCVBackend, "_icgn_precompute", staticmethod(failing_cache))
    engine = DICEngine(params)
    try:
        engine.set_reference_image(ref)
        result = engine.process_frame(ref.copy())
        assert engine._backend._icgn_precomp is None
        assert calls > 4
        assert np.isfinite(result.u).all()
        np.testing.assert_allclose(result.u, 0, atol=1e-6)
        np.testing.assert_allclose(result.v, 0, atol=1e-6)
    finally:
        engine.close()


def test_tiff_codec_failure_reads_only_failed_page_without_replay(monkeypatch, tmp_path):
    pages = _inject_tiff_pages(monkeypatch, ValueError)
    calls = []

    def bounded_decode(path, start, count, *, flags):
        assert count == 1
        assert flags == io_handler.cv2.IMREAD_UNCHANGED
        calls.append(start)
        return True, [pages[start]]

    monkeypatch.setattr(io_handler.cv2, "imreadmulti", bounded_decode)
    loader = ImageLoader(str(tmp_path / "injected.tif"))
    try:
        assert [int(frame[0, 0]) for frame in loader.frames()] == list(range(5))
        assert calls == [2]
    finally:
        loader.close()


def test_tiff_memory_failure_does_not_retry_or_duplicate_prefix(monkeypatch, tmp_path):
    _inject_tiff_pages(monkeypatch, MemoryError)
    monkeypatch.setattr(io_handler.cv2, "imreadmulti",
                        lambda *a, **kw: pytest.fail("allocation failure must not retry"))
    loader = ImageLoader(str(tmp_path / "injected.tif"))
    frames = loader.frames()
    try:
        assert int(next(frames)[0, 0]) == 0
        assert int(next(frames)[0, 0]) == 1
        with pytest.raises(MemoryError):
            next(frames)
        with pytest.raises(MemoryError):
            loader.get_frame(2)
    finally:
        frames.close()
        loader.close()


def test_failed_alternate_tiff_decoder_retains_structured_page_error(monkeypatch, tmp_path):
    from src.core.input_errors import ImagePageReadError

    monkeypatch.setattr(io_handler.cv2, "imreadmulti", lambda *a, **kw: (False, []))
    loader = ImageLoader(str(tmp_path / "unreadable.tif"))
    try:
        with pytest.raises(ImagePageReadError) as caught:
            loader._opencv_multipage_page(2)
        assert caught.value.page_number == 3
    finally:
        loader.close()


def test_alternate_tiff_native_allocation_failure_becomes_memory_error(monkeypatch, tmp_path):
    def no_memory(*args, **kwargs):
        error = io_handler.cv2.error("injected allocation failure")
        error.code = io_handler.cv2.Error.StsNoMem
        raise error

    monkeypatch.setattr(io_handler.cv2, "imreadmulti", no_memory)
    loader = ImageLoader(str(tmp_path / "unreadable.tif"))
    try:
        with pytest.raises(MemoryError):
            loader._opencv_multipage_page(2)
    finally:
        loader.close()


def test_real_tiff_alternate_decoder_defers_page_decoding_and_reads_selected_pages(
        monkeypatch, tmp_path):
    path = tmp_path / "small.tif"
    with tifffile.TiffWriter(path) as writer:
        for index in range(5):
            writer.write(np.full((8, 8), 10 + index, np.uint8), photometric="minisblack")
    monkeypatch.setattr(io_handler, "_use_tifffile_streaming", lambda: False)
    original = io_handler.cv2.imreadmulti
    calls = []

    def bounded_decode(filename, start, count, *, flags):
        assert count == 1
        calls.append(start)
        return original(filename, start, count, flags=flags)

    monkeypatch.setattr(io_handler.cv2, "imreadmulti", bounded_decode)
    loader = ImageLoader(str(path), start=1, end=5, step=2)
    try:
        assert loader.total_frames() == 2
        assert calls == []
        assert [int(frame[0, 0]) for frame in loader.frames()] == [11, 13]
        assert calls == [1, 3]
        assert int(loader.get_frame(1)[0, 0]) == 13
        assert calls == [1, 3, 3]
    finally:
        loader.close()


def test_real_rgb_tiff_streaming_and_random_access_agree(tmp_path):
    path = tmp_path / "colour.tif"
    rgb = np.empty((8, 8, 3), np.uint8)
    rgb[:] = [10, 20, 90]
    tifffile.imwrite(path, rgb, photometric="rgb")
    loader = ImageLoader(str(path))
    try:
        random = loader.get_frame(0)
        streamed = next(loader.frames())
        np.testing.assert_array_equal(streamed, random)
        np.testing.assert_array_equal(streamed[0, 0], [90, 20, 10])
    finally:
        loader.close()
