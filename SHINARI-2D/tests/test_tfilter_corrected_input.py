"""The filter over all results takes the corrected series of the display lanes.

With ``Apply correction`` on, the filter worker used to correct every frame
again on one thread of the window's process before filtering. It now filters
the corrected series the display preparation service prepared.
Both call the same correction with the same arguments, so the filtered result
must be the same bytes; this compares them with the real spawned service for
each correction scope, for results whose strain comes from IC-GN's gradients,
and for results carrying image rematch candidates. The filtered frames must not
keep the display cache's arrays either.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.core.correction import CorrectionParameters
from src.core.temporal_filter import TemporalFilterParameters
from src.gui import app_window as aw
from src.gui.display_preparation import DisplayPreparationService
from tests.test_display_preparation_process import POST, _result, _same_result

STEP = 5
FILTER = TemporalFilterParameters(
    enabled=True, hampel_on=True, hampel_window=3, median_on=True, median_window=3,
    moving_avg_on=True, moving_avg_window=3)


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    owner = DisplayPreparationService(
        tmp_path_factory.mktemp("tfilter-corrected"), memory_budget_bytes=128 * 1024 ** 2)
    yield owner
    owner.close()


def _rematch_series(count):
    from tests.test_correction_rematch import attach_evidence, make_result

    series = []
    for index in range(count):
        base = make_result(points=((4, 4), (2, 6)))
        shift = np.float32(.07 * index)
        uv = base.displacements.copy()
        uv[..., 0] += shift
        base = dataclasses.replace(
            base, displacements=uv, grid_x=base.grid_x + shift)
        attach_evidence(base, points=((4, 4), (2, 6)))
        series.append(base)
    return series


def _series(kind, count=6):
    if kind == "rematch":
        return _rematch_series(count)
    return [_result(index, affine=(kind == "icgn"), shape=(9, 10)) for index in range(count)]


def _filtered(results, *, correction=None, detach_from=None, measure="engineering"):
    out, failures = [], []
    worker = aw._TemporalFilterWorker(
        results=list(results), tfilter_params=FILTER, correction_params=correction,
        step_size=STEP, displacement_smoothing_sigma=POST["displacement_smoothing_sigma"],
        strain_window=POST["strain_window"], disp_reg_lambda=POST["disp_reg_lambda"],
        fps=0.0, source_measure=measure, detach_from=detach_from)
    worker.computed.connect(out.append)
    worker.failed.connect(failures.append)
    worker.run()
    assert failures == []
    return out[0]


def _corrected_by_the_display_lanes(service, raw, params, measure="engineering"):
    done, failures = [], []
    worker = aw._CorrectedResultsWorker(
        results=list(raw), params=params, step_size=STEP,
        sigma=POST["displacement_smoothing_sigma"], strain_window=POST["strain_window"],
        disp_reg_lambda=POST["disp_reg_lambda"], source_measure=measure,
        preparation_service=service)
    worker.done.connect(done.append)
    worker.failed.connect(failures.append)
    worker.run()
    assert failures == [] and len(done) == 1
    return done[0]


@pytest.mark.parametrize("kind", ["grid", "icgn", "rematch"])
@pytest.mark.parametrize("scope", ["off", "outliers_only", "all_points"])
def test_filtering_the_lanes_corrected_series_gives_the_same_bytes(app, service, kind, scope):
    raw = _series(kind)
    if scope == "off":
        before = _filtered(raw)
        after = _filtered(raw)
        corrected = None
    else:
        params = CorrectionParameters(enabled=True, mode=scope, polyfit_window=2,
                                      polyfit_degree=1 if kind == "grid" else 2)
        # Before: the worker corrected every frame itself, then filtered.
        before = _filtered(raw, correction=params)
        # After: the display lanes correct, the worker only filters.
        corrected = _corrected_by_the_display_lanes(service, raw, params)
        assert len(corrected) == len(raw)
        after = _filtered(corrected, detach_from=raw)
    assert len(before) == len(after) == len(raw)
    for actual, expected in zip(after, before):
        _same_result(actual, expected)
    if corrected is None:
        return
    for result, source, original in zip(after, corrected, raw):
        for field in dataclasses.fields(result):
            value = getattr(result, field.name)
            if isinstance(value, np.ndarray):
                # Nothing the filter result keeps is the display cache's array.
                assert value is not getattr(source, field.name, None) or (
                    value is getattr(original, field.name, None)), field.name


def test_detaching_copies_only_arrays_inherited_from_the_corrected_frame():
    raw = _series("grid", count=1)[0]
    corrected = dataclasses.replace(
        raw, correlation=raw.correlation.copy(),
        correction_source=np.ones_like(raw.correction_source))
    filtered = dataclasses.replace(corrected, exx=raw.exx * 2)
    (detached,) = aw._detach_inherited_arrays([filtered], [corrected], [raw])
    assert detached is not filtered
    assert detached.correlation is not corrected.correlation
    assert detached.correction_source is not corrected.correction_source
    np.testing.assert_array_equal(detached.correlation, corrected.correlation)
    np.testing.assert_array_equal(detached.correction_source, corrected.correction_source)
    # The raw frame's own arrays and the filter's new ones are kept as they are.
    assert detached.grid_x is raw.grid_x
    assert detached.exx is filtered.exx
    # Nothing to copy: the same object comes back.
    (same,) = aw._detach_inherited_arrays([raw], [raw], [raw])
    assert same is raw
