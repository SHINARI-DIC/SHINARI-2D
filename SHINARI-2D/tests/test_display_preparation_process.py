"""Numerical and lifetime contracts for the real spawned display preparer.

These tests cover display preparation; they do not measure GUI paint or flush performance.
The unchanged correction, strain and temporal-filter functions supply the
reference results; every frame, DIC field and existing display component is
compared before any display range or colour conversion.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, fields
import gc
import os
import threading
import time

import numpy as np
import pytest

from src.core.correction import CorrectionParameters, apply_correction_to_result
from src.core.dic_engine import (
    DICResult, inplane_jacobian_from_gradients,
    recompute_result_strain_measure, strain_tensor_from_gradients,
)
from src.core.temporal_filter import TemporalFilterParameters, apply_temporal_filter
from src.gui.display_preparation import (
    DisplayPreparationCancelled, DisplayPreparationClosed,
    DisplayPreparationError, DisplayPreparationService,
)


COMPONENTS = (
    "u", "v", "exx", "eyy", "exy", "e1", "e2", "theta_p",
    "correlation", "ezz", "ezz_finite", "gamma_eq",
)
# What the correction and the strain conversion publish: the stored components.
# Only the identity operation also publishes the derived ones.
RESULT_COMPONENTS = ("u", "v", "exx", "eyy", "exy", "correlation")
MEASURES = ("engineering", "green_lagrange", "true")
POST = dict(displacement_smoothing_sigma=0.4, strain_window=3, disp_reg_lambda=0.2)


def _result(index=0, *, affine=True, shape=(7, 8)):
    yy, xx = np.indices(shape, dtype=np.float64)
    x, y = 20 + 5 * xx, 30 + 5 * yy
    u = (.025 * x + .007 * y + .21 * index ** 2).astype(np.float32)
    v = (-.004 * x - .014 * y + .03 * index).astype(np.float32)
    u[3, 3] += 4
    v[3, 3] -= 3
    u[0, 0] = v[0, 0] = np.nan
    gradients = [np.full(shape, value + index * .0001, np.float64)
                 for value in (.025, .007, -.004, -.014)]
    for gradient in gradients:
        gradient[0, 0] = np.nan
    exx, eyy, exy = strain_tensor_from_gradients(*gradients, "engineering")
    corr = np.full(shape, .97, np.float32)
    corr[0, 0] = np.nan
    subsets = np.full(shape, 25, np.uint16)
    subsets[0, 0] = 0
    source = np.zeros(shape, np.uint8)
    source[0, 0] = 3
    return DICResult(
        displacements=np.stack((u, v), axis=-1), correlation=corr,
        exx=exx, eyy=eyy, exy=exy,
        grid_x=x + np.where(np.isfinite(u), u, 0),
        grid_y=y + np.where(np.isfinite(v), v, 0), backend="OpenCV",
        affine_dudx=gradients[0], affine_dudy=gradients[1],
        affine_dvdx=gradients[2], affine_dvdy=gradients[3],
        strain_from_affine=affine,
        inplane_jacobian=inplane_jacobian_from_gradients(*gradients),
        progressive_subset_size=subsets,
        progressive_diagnostics={"enabled": True, "frame": index,
                                 "stages": [{"subset_size": 25, "accepted": int(u.size - 1)}]},
        correction_source=source,
    )


def _same_value(actual, expected, path="value"):
    if isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray), path
        assert actual.dtype == expected.dtype, path
        assert actual.shape == expected.shape, path
        if expected.dtype.kind in "fc":
            np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected), err_msg=path)
        assert actual.tobytes(order="C") == expected.tobytes(order="C"), path
    elif isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), path
        for key in expected:
            _same_value(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected), path
        for index, (a, b) in enumerate(zip(actual, expected)):
            _same_value(a, b, f"{path}[{index}]")
    else:
        assert actual == expected, path


def _same_result(actual, expected):
    assert isinstance(actual, DICResult)
    for field in fields(DICResult):
        _same_value(getattr(actual, field.name), getattr(expected, field.name), field.name)


def _same_prepared(prepared, expected, operation="identity"):
    """The prepared result and every display component equal the direct calculation.

    The correction and the strain conversion publish only the stored
    components; the derived ones then come from the prepared result's
    properties, as the display calculates them, and must equal them too.
    """
    _same_result(prepared.result, expected)
    published = COMPONENTS if operation == "identity" else RESULT_COMPONENTS
    assert set(prepared.components) == set(published)
    for name in COMPONENTS:
        actual = (prepared.components[name] if name in published
                  else getattr(prepared.result, name))
        _same_value(actual, getattr(expected, name), name)


def _wait_until(predicate, *, timeout=15.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "display worker did not reach the expected state"
        time.sleep(.005)


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    owner = DisplayPreparationService(
        tmp_path_factory.mktemp("display-process"), memory_budget_bytes=128 * 1024 ** 2)
    yield owner
    owner.close()


@pytest.mark.parametrize("affine", [False, True], ids=["grid", "affine"])
@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("operation", ["correction", "strain"])
def test_existing_calculation_bytes_for_every_frame_and_component(service, operation, measure, affine):
    raw = [_result(i, affine=affine) for i in range(3)]
    originals = deepcopy(raw)
    if operation == "correction":
        params = CorrectionParameters(enabled=True, polyfit_window=2, polyfit_degree=1)
        settings = dict(correction_params=asdict(params), step_size=5, measure=measure, **POST)
        expected = [apply_correction_to_result(r, params, 5, measure=measure, **POST) for r in raw]
    else:
        settings = dict(measure=measure, step=5, source_measure="engineering",
                        force_recompute=True, **POST)
        expected = [recompute_result_strain_measure(r, **settings) for r in raw]
    before_pid = service.child_pid
    prepared = [service.prepare(r, operation=operation, settings=settings,
                series_key=f"{operation}-{measure}-{affine}", frame_index=i, frame_count=len(raw))
                for i, r in enumerate(raw)]
    assert service.child_pid is not None and service.child_pid != os.getpid()
    if before_pid is not None:
        assert service.child_pid == before_pid
    for actual, reference, source, original in zip(prepared, expected, raw, originals):
        _same_prepared(actual, reference, operation)
        _same_result(source, original)
        if operation == "strain":
            # Strain conversion must keep the parent geometry/provenance, which
            # are also used to match finite-strain project-save snapshots.
            assert actual.result.displacements is source.displacements
            assert actual.result.grid_x is source.grid_x
            assert actual.result.grid_y is source.grid_y


def test_identity_prepares_explicitly_filtered_results_without_filtering_again(service):
    raw = [_result(i, affine=False) for i in range(3)]
    filtered = apply_temporal_filter(raw,
        TemporalFilterParameters(enabled=True, moving_avg_on=True, moving_avg_window=3),
        fps=100, recompute_strain_from_displacement=True, step_size=5, **POST)
    assert any(a.displacements.tobytes() != b.displacements.tobytes() for a, b in zip(raw, filtered))
    originals = deepcopy(filtered)
    pid = service.child_pid
    for i, result in enumerate(filtered):
        prepared = service.prepare(result, operation="identity", series_key="already-filtered",
                                   frame_index=i, frame_count=len(filtered))
        _same_prepared(prepared, originals[i])
        _same_result(result, originals[i])
    assert service.child_pid == pid


def test_identity_and_strain_preserve_source_bound_rematch_metadata(service):
    from tests.test_correction_rematch import attach_evidence, make_result

    raw = make_result()
    attach_evidence(raw)
    original = deepcopy(raw)
    identity = service.prepare(raw, series_key="rematch-identity")
    _same_prepared(identity, original)
    settings = dict(measure="true", step=5, source_measure="engineering", **POST)
    expected = recompute_result_strain_measure(raw, **settings)
    converted = service.prepare(raw, operation="strain", settings=settings,
                                series_key="rematch-strain")
    _same_prepared(converted, expected, "strain")
    _same_result(raw, original)


def test_different_content_or_settings_cannot_reuse_same_shape(service):
    raw = _result()
    settings = dict(measure="true", step=5, source_measure="engineering", **POST)
    first = service.prepare(raw, operation="strain", settings=settings, series_key="same-shape")
    other = _result(2)
    second = service.prepare(other, operation="strain", settings=settings, series_key="same-shape")
    changed = dict(settings, measure="green_lagrange")
    third = service.prepare(raw, operation="strain", settings=changed, series_key="same-shape")
    assert len({first.cache_key, second.cache_key, third.cache_key}) == 3
    _same_prepared(second, recompute_result_strain_measure(other, **settings), "strain")
    _same_prepared(third, recompute_result_strain_measure(raw, **changed), "strain")


def test_zero_budget_continues_with_exact_values_on_disk(tmp_path):
    owner = DisplayPreparationService(tmp_path / "disk", memory_budget_bytes=0)
    try:
        raw = _result()
        settings = dict(measure="true", step=5, source_measure="engineering", **POST)
        got = owner.prepare(raw, operation="strain", settings=settings, series_key="disk-result")
        _same_prepared(got, recompute_result_strain_measure(raw, **settings), "strain")
        assert list((tmp_path / "disk").rglob("*.npy"))
    finally:
        owner.close()


def test_completed_disk_cache_reopens_without_starting_child_and_reattaches_new_raw(tmp_path):
    root = tmp_path / "reopen"
    raw = _result()
    settings = dict(measure="true", step=5, source_measure="engineering", **POST)
    expected = recompute_result_strain_measure(raw, **settings)
    with DisplayPreparationService(root, memory_budget_bytes=0) as first:
        prepared = first.prepare(raw, operation="strain", settings=settings)
        _same_prepared(prepared, expected, "strain")
        # Records are written in the background; closing does not wait.
        assert first.wait_persisted(timeout=30)
    fresh_raw = deepcopy(raw)
    with DisplayPreparationService(root, memory_budget_bytes=0) as second:
        reused = second.prepare(fresh_raw, operation="strain", settings=settings)
        _same_prepared(reused, expected, "strain")
        assert reused.result.displacements is fresh_raw.displacements
        assert reused.result.grid_x is fresh_raw.grid_x
        assert second.statistics["cache_hits"] == 1
        assert second.child_pid is None and second.statistics["child_starts"] == 0


def test_paused_background_leaves_current_frame_priority_usable(tmp_path):
    owner = DisplayPreparationService(tmp_path / "priority")
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        owner.set_paused(True)
        pending = [pool.submit(owner.prepare, _result(i), series_key="background",
                              frame_index=i, frame_count=3) for i in range(2)]
        current = owner.prepare(_result(2), series_key="background", frame_index=2,
                                frame_count=3, priority=True)
        _same_prepared(current, _result(2))
        assert all(not request.done() for request in pending)
        owner.set_paused(False)
        for index, request in enumerate(pending):
            _same_prepared(request.result(timeout=15), _result(index))
        assert owner.statistics["child_starts"] == 1
    finally:
        owner.close()
        pool.shutdown(wait=True)


def test_cancel_after_output_allocation_can_retry_the_same_frame(tmp_path, monkeypatch):
    owner = DisplayPreparationService(tmp_path / "publication")
    pool = ThreadPoolExecutor(max_workers=1)
    cancelled, observed, allocated, release = (threading.Event() for _ in range(4))
    raw = _result(1)
    try:
        retained = owner.prepare(_result(), series_key="retained")
        original = owner._store.allocate_frame

        def observe_allocation(*args, **kwargs):
            result = original(*args, **kwargs)
            if not allocated.is_set():
                allocated.set()
                assert release.wait(10), "test did not release the observed output allocation"
            return result

        def is_cancelled():
            if cancelled.is_set():
                observed.set()
                return True
            return False

        # Observe the real parent allocation, without replacing child maths or
        # IPC. This fixes cancellation precisely before publication begins.
        monkeypatch.setattr(owner._store, "allocate_frame", observe_allocation)
        pending = pool.submit(owner.prepare, raw, series_key="retry", is_cancelled=is_cancelled)
        assert allocated.wait(15)
        cancelled.set()
        assert observed.wait(5)
        release.set()
        with pytest.raises(DisplayPreparationCancelled):
            pending.result(timeout=15)
        retry = owner.prepare(raw, series_key="retry")
        _same_prepared(retry, raw)
        _same_prepared(retained, _result())
    finally:
        cancelled.set()
        release.set()
        owner.close()
        pool.shutdown(wait=True)


@pytest.mark.parametrize("fault", ["cancel", "child-exit"])
def test_active_request_failure_never_publishes_and_next_request_recovers(tmp_path, fault):
    owner = DisplayPreparationService(tmp_path / fault, memory_budget_bytes=128 * 1024 ** 2)
    event = threading.Event()
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        retained = owner.prepare(_result(), series_key="retained")
        retained_bytes = retained.components["exx"].tobytes()
        retained_allocated = owner.statistics["storage"]["ram_allocated_bytes"]
        pid = owner.child_pid
        params = CorrectionParameters(enabled=True, mode="all_points", polyfit_window=2, polyfit_degree=2)
        pending = pool.submit(owner.prepare, _result(shape=(160, 160)),
            operation="correction", settings=dict(correction_params=asdict(params), step_size=5),
            series_key="interrupted", is_cancelled=event.is_set)
        _wait_until(lambda: owner.statistics["active_phase"] == "computing" and
                    owner.statistics["active_request_id"] is not None)
        child = owner.worker_process
        assert child is not None and child.pid == pid
        if fault == "cancel":
            event.set()
            expected_error = DisplayPreparationCancelled
        else:
            child.terminate()
            expected_error = DisplayPreparationError
        with pytest.raises(expected_error):
            pending.result(timeout=15)
        assert retained.components["exx"].tobytes() == retained_bytes
        assert owner.statistics["storage"]["ram_allocated_bytes"] == retained_allocated
        recovered = owner.prepare(_result(1), series_key="recovered")
        _same_prepared(recovered, _result(1))
        if fault == "cancel":
            # A cancelled frame is abandoned unpublished inside the same child,
            # which stays usable: a settings change must not restart every lane.
            assert child.is_alive() and owner.child_pid == pid
            assert owner.statistics["child_starts"] == 1
        else:
            child.join(timeout=5)
            assert not child.is_alive()
            assert owner.child_pid is not None and owner.child_pid != pid
    finally:
        event.set()
        owner.close()
        pool.shutdown(wait=True)


def test_close_keeps_existing_views_alive_and_rejects_new_work(tmp_path):
    owner = DisplayPreparationService(tmp_path / "close", memory_budget_bytes=0)
    prepared = owner.prepare(_result(), series_key="held")
    child = owner.worker_process
    view = np.asarray(prepared.components["exx"])[1:, 1:]
    expected = view.copy()
    result = prepared.result
    result_bytes = result.exx.tobytes()
    del prepared
    owner.close()
    owner.close()
    gc.collect()
    _same_value(view, expected)
    assert result.exx.tobytes() == result_bytes
    if child is not None:
        child.join(timeout=5)
        assert not child.is_alive()
    with pytest.raises(DisplayPreparationClosed):
        owner.prepare(_result(1))


def test_close_does_not_wait_for_cache_records_on_a_stalled_disk(tmp_path, monkeypatch):
    # The GUI closes a project with close() (joining the lanes); the cache
    # records are still written afterwards, off the closing thread.
    from src.gui import display_cache_store as store_module
    entered, release = threading.Event(), threading.Event()
    original = store_module._write_bytes

    def stalled(*args):
        entered.set()
        release.wait(60)
        return original(*args)

    monkeypatch.setattr(store_module, "_write_bytes", stalled)
    root = tmp_path / "stalled"
    owner = DisplayPreparationService(root, memory_budget_bytes=128 * 1024 ** 2)
    try:
        raw = _result()
        _same_prepared(owner.prepare(raw, series_key="stalled", frame_index=0, frame_count=2), raw)
        assert entered.wait(15)
        started = time.monotonic()
        owner.close()
        assert time.monotonic() - started < 5.0
        assert not list(root.glob("f*.json"))
    finally:
        release.set()
        owner.close()
    assert owner.wait_persisted(timeout=30)
    assert len(list(root.glob("f*.json"))) == 1
    with DisplayPreparationService(root, memory_budget_bytes=0) as reopened:
        _same_prepared(reopened.prepare(deepcopy(raw)), raw)
        assert reopened.statistics["cache_hits"] == 1


def test_warmup_imports_without_results_and_first_prepare_reuses_child(tmp_path):
    owner = DisplayPreparationService(tmp_path / "warmup")
    try:
        owner.warmup()
        owner.warmup()
        _wait_until(lambda: owner.statistics["child_ready"])
        child = owner.worker_process
        stats = owner.statistics
        assert stats["warmup_status"] == "ready" and stats["warmup_error"] is None
        assert stats["requests_started"] == stats["requests_completed"] == 0
        assert stats["storage"]["ram_allocated_bytes"] == 0
        assert stats["child_starts"] == 1
        raw = _result()
        _same_prepared(owner.prepare(raw), raw)
        assert owner.worker_process is child
        assert owner.statistics["child_starts"] == 1
    finally:
        owner.close()


def test_warmup_during_pause_allows_priority_before_speculative_frame(tmp_path):
    owner = DisplayPreparationService(tmp_path / "paused-warmup")
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        owner.set_paused(True)
        background = pool.submit(owner.prepare, _result(), series_key="background")
        _wait_until(lambda: len(owner._pending) == 1)
        owner.warmup()
        _wait_until(lambda: owner.statistics["child_ready"])
        child = owner.worker_process
        assert not background.done()
        assert owner.statistics["requests_started"] == 0
        current = _result(1)
        priority = pool.submit(owner.prepare, current, series_key="display", priority=True)
        _same_prepared(priority.result(timeout=15), current)
        assert not background.done()
        assert owner.worker_process is child
        owner.set_paused(False)
        _same_prepared(background.result(timeout=15), _result())
        assert owner.statistics["child_starts"] == 1
    finally:
        owner.close()
        pool.shutdown(wait=True)


def test_close_without_wait_during_bootstrap_recovers_owned_child(tmp_path, monkeypatch):
    owner = DisplayPreparationService(tmp_path / "warmup-close")
    reached, release = threading.Event(), threading.Event()
    original = owner._wait_child_ready

    def observed_wait(request):
        reached.set()
        assert release.wait(10)
        return original(request)

    monkeypatch.setattr(owner, "_wait_child_ready", observed_wait)
    try:
        owner.warmup()
        assert reached.wait(15)
        child = owner.worker_process
        assert child is not None
        start = time.monotonic()
        owner.close(wait=False)
        assert time.monotonic() - start < .2
        assert not owner.statistics["child_ready"]
        release.set()
        owner.close()
        assert not child.is_alive()
        assert owner.child_pid is None
        assert owner.statistics["warmup_status"] == "closed"
        with pytest.raises(DisplayPreparationClosed):
            owner.warmup()
    finally:
        release.set()
        owner.close()


def test_warmup_child_exit_is_recorded_and_prepare_restarts(tmp_path, monkeypatch):
    owner = DisplayPreparationService(tmp_path / "warmup-exit")
    reached, release = threading.Event(), threading.Event()
    original = owner._wait_child_ready

    def observed_wait(request):
        reached.set()
        assert release.wait(10)
        return original(request)

    monkeypatch.setattr(owner, "_wait_child_ready", observed_wait)
    try:
        owner.warmup()
        assert reached.wait(15)
        child = owner.worker_process
        assert child is not None
        child.terminate()
        child.join(timeout=5)
        release.set()
        _wait_until(lambda: owner.statistics["warmup_status"] == "failed")
        stats = owner.statistics
        assert not stats["child_ready"] and stats["warmup_error"]
        assert owner.child_pid is None
        monkeypatch.setattr(owner, "_wait_child_ready", original)
        raw = _result(1)
        _same_prepared(owner.prepare(raw), raw)
        assert owner.statistics["child_ready"]
        assert owner.statistics["child_starts"] == 2
    finally:
        release.set()
        owner.close()


def test_first_prepare_cancel_during_bootstrap_releases_child_and_staging(tmp_path, monkeypatch):
    owner = DisplayPreparationService(tmp_path / "bootstrap-cancel")
    pool = ThreadPoolExecutor(max_workers=1)
    reached, release, cancel, observed = (threading.Event() for _ in range(4))
    original = owner._wait_child_ready

    def observed_wait(request):
        reached.set()
        assert release.wait(10)
        return original(request)

    def is_cancelled():
        if cancel.is_set():
            observed.set()
            return True
        return False

    monkeypatch.setattr(owner, "_wait_child_ready", observed_wait)
    try:
        pending = pool.submit(owner.prepare, _result(), is_cancelled=is_cancelled)
        assert reached.wait(15)
        child = owner.worker_process
        assert child is not None
        cancel.set()
        assert observed.wait(5)
        release.set()
        with pytest.raises(DisplayPreparationCancelled):
            pending.result(timeout=15)
        assert not child.is_alive()
        stats = owner.statistics
        assert stats["child_pid"] is None and not stats["child_ready"]
        assert stats["warmup_error"] is None
        assert stats["storage"]["ram_used_bytes"] == 0
        assert stats["requests_completed"] == 0
        monkeypatch.setattr(owner, "_wait_child_ready", original)
        raw = _result(1)
        _same_prepared(owner.prepare(raw), raw)
        assert owner.statistics["child_starts"] == 2
    finally:
        cancel.set()
        release.set()
        owner.close()
        pool.shutdown(wait=True)


def test_queued_cancel_finishes_while_warmup_waits_and_preserves_child(tmp_path, monkeypatch):
    owner = DisplayPreparationService(tmp_path / "warmup-queued-cancel")
    pool = ThreadPoolExecutor(max_workers=1)
    reached, release, cancel = (threading.Event() for _ in range(3))
    original = owner._wait_child_ready

    def observed_wait(request):
        assert request is None
        reached.set()
        assert release.wait(10)
        return original(request)

    monkeypatch.setattr(owner, "_wait_child_ready", observed_wait)
    try:
        owner.warmup()
        assert reached.wait(15)
        child = owner.worker_process
        pending = pool.submit(owner.prepare, _result(), is_cancelled=cancel.is_set)
        _wait_until(lambda: len(owner._pending) == 1)
        cancel.set()
        with pytest.raises(DisplayPreparationCancelled):
            pending.result(timeout=3)
        # The bootstrap gate is still closed: cancellation did not wait for
        # child import completion or terminate the independently owned warmup.
        assert not release.is_set() and child.is_alive()
        stats = owner.statistics
        assert stats["requests_started"] == 0 and not stats["child_ready"]
        release.set()
        _wait_until(lambda: owner.statistics["child_ready"])
        raw = _result(1)
        _same_prepared(owner.prepare(raw), raw)
        assert owner.worker_process is child
        assert owner.statistics["child_starts"] == 1
    finally:
        cancel.set()
        release.set()
        owner.close()
        pool.shutdown(wait=True)
