"""Time-series extraction asks for the point's pages only while they are slow to read.

For long series ``_extract_base`` times its reads in chunks of frames. When
consecutive chunks take longer per frame than resident memory does (pages read
back one fault at a time), it hands Windows one list of the memory ranges
around the selected point in every remaining frame (PrefetchVirtualMemory) and
keeps reading with the unchanged loop. The request must never compute a
derived property, must not be made for resident series (nor for one chunk
slowed alone by another thread or a collection), and the extracted bytes must
equal those of the loop alone.
"""
from __future__ import annotations

import itertools
import os

import numpy as np
import pytest

from src.core.dic_engine import DICResult
from src.gui import subset_timeseries_dialog as dialog


def _results(n=300, shape=(9, 11)):
    rng = np.random.default_rng(29)
    out = []
    for i in range(n):
        result = DICResult(displacements=rng.normal(size=(*shape, 2)),
                           correlation=rng.random(shape).astype(np.float32),
                           exx=rng.normal(size=shape).astype(np.float32),
                           eyy=rng.normal(size=shape), exy=rng.normal(size=shape),
                           grid_x=rng.random(shape), grid_y=rng.random(shape))
        if i % 3 == 0:
            result._prepared_display_components = {"e1": rng.normal(size=shape)}
        out.append(result)
    if n > 200:
        out[150].exx = np.zeros((2, 2), dtype=np.float32)  # this frame cannot supply the point
        out[151].eyy = None
    return out


def _clock(monkeypatch, step):
    ticks = itertools.count()
    monkeypatch.setattr(dialog, "_clock", lambda: next(ticks) * step)


def _chunk_durations(monkeypatch, durations):
    """A clock whose successive chunks take the given seconds, then a microsecond each."""
    times = list(itertools.accumulate(durations, initial=0.0))
    ticks = iter(times)
    now = [times[-1]]

    def clock():
        now[0] = next(ticks, now[0] + 1e-6)
        return now[0]

    monkeypatch.setattr(dialog, "_clock", clock)


def _first_request_index(slow_chunks):
    """Index of the first frame left to request after that many slow chunks."""
    return slow_chunks * dialog._PREFETCH_CHUNK_FRAMES


def _recorded_requests(monkeypatch):
    calls = []
    original = dialog._prefetch_point_pages

    def recorded(results, name, row, col):
        calls.append(len(results))
        return original(results, name, row, col)

    monkeypatch.setattr(dialog, "_prefetch_point_pages", recorded)
    return calls


def _address(array, row, col):
    return array[row:row + 1, col:col + 1].__array_interface__["data"][0]


@pytest.mark.parametrize("name", ["exx", "eyy", "correlation", "u", "v", "e1", "e2", "ezz_finite"])
def test_extracted_bytes_equal_the_loop_alone(monkeypatch, name):
    results = _results()
    _clock(monkeypatch, 1.0)  # every chunk looks slow: the request is made
    calls = _recorded_requests(monkeypatch)
    with_request = dialog._extract_base(results, 4, 7, name)
    assert calls == [len(results) - _first_request_index(dialog._PREFETCH_SLOW_CHUNKS)]
    monkeypatch.setattr(dialog, "_prefetch_point_pages", lambda *args: False)
    alone = dialog._extract_base(results, 4, 7, name)
    assert with_request.dtype == alone.dtype == np.float64
    assert with_request.tobytes() == alone.tobytes()


def test_no_request_for_fast_chunks_or_short_series(monkeypatch):
    calls = _recorded_requests(monkeypatch)
    _clock(monkeypatch, 1e-6)  # resident pages: about a microsecond per read
    dialog._extract_base(_results(), 4, 7, "exx")
    _clock(monkeypatch, 1.0)
    dialog._extract_base(_results(n=dialog._PREFETCH_MIN_FRAMES - 1), 4, 7, "exx")
    assert calls == []


def test_one_slow_chunk_alone_makes_no_request(monkeypatch):
    """Another thread, a collection or the scheduler can delay one chunk of resident reads."""
    assert dialog._PREFETCH_SLOW_CHUNKS >= 2
    slow, fast = 1.0, 1e-6
    calls = _recorded_requests(monkeypatch)
    results = _results()
    chunks = (len(results) - 1) // dialog._PREFETCH_CHUNK_FRAMES
    _chunk_durations(monkeypatch, [slow, fast] * chunks)
    alternating = dialog._extract_base(results, 4, 7, "exx")
    assert calls == []
    _chunk_durations(monkeypatch, [fast] + [slow] * dialog._PREFETCH_SLOW_CHUNKS)
    paged = dialog._extract_base(results, 4, 7, "exx")
    assert calls == [len(results) - _first_request_index(1 + dialog._PREFETCH_SLOW_CHUNKS)]
    assert paged.tobytes() == alternating.tobytes()


def test_request_never_computes_a_derived_property(monkeypatch):
    results = _results()
    calls = []
    original = DICResult.e2

    def counted(self):
        calls.append(1)
        return original.fget(self)

    monkeypatch.setattr(DICResult, "e2", property(counted))
    _clock(monkeypatch, 1.0)
    dialog._extract_base(results, 4, 7, "e2")
    assert len(calls) == len(results) + 1  # the first-frame check, then the loop
    calls.clear()
    assert not dialog._prefetch_point_pages(results, "e2", 4, 7)  # nothing stored to request
    assert not calls


def test_requested_range_covers_the_frame_array_in_whole_pages():
    result = _results(n=1)[0]
    for name in ("exx", "eyy", "u", "v"):
        array = getattr(result, name)
        start, length = dialog._stored_point_range(result, name, 4, 7)
        assert start % 4096 == 0 and length % 4096 == 0 and length > 0
        first, last = _address(array, 0, 0), _address(array, 8, 10) + array.itemsize
        assert start <= first and last <= start + length  # small arrays: all of it
    e1 = result._prepared_display_components["e1"]
    start, length = dialog._stored_point_range(result, "e1", 4, 7)
    assert start <= _address(e1, 0, 0) and _address(e1, 8, 10) < start + length
    assert dialog._stored_point_range(result, "theta_p", 4, 7) is None
    assert dialog._stored_point_range(result, "exx", 9, 0) is None


def test_requested_range_of_a_large_array_is_capped_around_the_point():
    big = _results(n=1, shape=(400, 400))[0]
    start, length = dialog._stored_point_range(big, "eyy", 200, 200)
    point = _address(big.eyy, 200, 200)
    assert length <= dialog._PREFETCH_SPAN_BYTES + 2 * 4096
    assert start <= point < start + length


@pytest.mark.skipif(os.name != "nt", reason="PrefetchVirtualMemory is a Windows API")
def test_windows_accepts_the_page_request():
    assert dialog._prefetch_point_pages(_results(), "exx", 4, 7)
