"""Exports reuse identical display preparation without changing a byte.

Corrections and strain conversions prepared for the display may replace an
export's own calculation. These tests compare complete per-subset CSV files
with complete, partial and no reuse, check that every differing setting or
input disables it, and compare the real display child process with the
export's own calculation bit for bit.

The display child limits BLAS to one thread. The product process does the
same by default (``src/main.py``), so the export tests run with one BLAS
thread; reuse is refused otherwise.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import threading
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QSignalBlocker
from threadpoolctl import threadpool_info, threadpool_limits

from src.core import correction as correction_module
from src.core.correction import CorrectionParameters, apply_correction_to_result
from src.core.dic_engine import (
    DICParameters, DICResult, inplane_jacobian_from_gradients,
    recompute_result_strain_measure, strain_fields_and_jacobian_from_displacement,
    strain_tensor_from_gradients,
)
from src.core.io_handler import ResultExporter
from src.core.temporal_filter import TemporalFilterParameters
from src.gui import app_window as aw
from src.gui import export_reuse
from src.gui.display_preparation import DisplayPreparationService
from src.gui.export_reuse import (
    ExportReuse, SeriesReuse, collect_export_reuse, correction_settings,
    results_identical, strain_settings,
)


ORDER = ResultExporter.SUBSET_COMPONENTS


@contextmanager
def single_blas():
    with threadpool_limits(limits=1, user_api="blas"):
        yield


def _frame(index, *, shape=(18, 26), affine=False, backend="OpenCV/ICGN", seed=5,
           outlier_fraction=0.03, missing_fraction=0.01):
    rng = np.random.default_rng(seed + index)
    yy, xx = np.indices(shape, dtype=np.float64)
    x, y = 20 + 5 * xx, 30 + 5 * yy
    u = (0.004 * x + 0.002 * y + 0.2 * np.sin(x / 40.0 + index)
         + rng.normal(0.0, 0.02, shape))
    v = -0.003 * y + 0.001 * x + rng.normal(0.0, 0.02, shape)
    outliers = rng.random(shape) < outlier_fraction
    u[outliers] += 3.0
    v[outliers] -= 2.0
    missing = rng.random(shape) < missing_fraction
    u[missing] = np.nan
    v[missing] = np.nan
    u, v = u.astype(np.float32), v.astype(np.float32)
    if affine:
        gradients = [np.full(shape, value) + rng.normal(0.0, 1e-4, shape)
                     for value in (0.004, 0.002, 0.001, -0.003)]
        for gradient in gradients:
            gradient[missing] = np.nan
        exx, eyy, exy = strain_tensor_from_gradients(*gradients, "engineering")
        jacobian = inplane_jacobian_from_gradients(*gradients)
    else:
        gradients = [None] * 4
        exx, eyy, exy, jacobian = strain_fields_and_jacobian_from_displacement(u, v, 5)
    correlation = np.clip(0.95 + rng.normal(0.0, 0.02, shape), -1, 1).astype(np.float32)
    return DICResult(
        displacements=np.stack([u, v], axis=-1), correlation=correlation,
        exx=exx, eyy=eyy, exy=exy,
        grid_x=x + np.where(np.isfinite(u), u, 0), grid_y=y + np.where(np.isfinite(v), v, 0),
        backend=backend, affine_dudx=gradients[0], affine_dudy=gradients[1],
        affine_dvdx=gradients[2], affine_dvdy=gradients[3], strain_from_affine=affine,
        inplane_jacobian=jacobian,
    )


def _frames(count=6, **kwargs):
    return [_frame(index, **kwargs) for index in range(count)]


def _prepare_window(w, monkeypatch, frames, *, sigma=0.0, strain_window=1, lam=0.0,
                    measure="engineering", display_measure=None):
    """Install results the way a completed analysis does, without workers."""
    w._chk_correction.setChecked(True)          # before results: no prewarm starts
    w._thread = None
    w._results = list(frames)
    w._results_generation += 1
    w._analysis_params = DICParameters(step_size=5)
    w._result_strain_measure_value = measure
    monkeypatch.setattr(w, "_displacement_smoothing_sigma_value", lambda: sigma)
    monkeypatch.setattr(w, "_disp_reg_lambda_value", lambda: lam)
    with QSignalBlocker(w._spin_strain_window):
        w._spin_strain_window.setValue(strain_window)
    combo = w._combo_strain_measure
    with QSignalBlocker(combo):
        combo.setCurrentIndex(combo.findData(display_measure or measure))
    return w._results


def _correction_args(w):
    return (dataclasses.replace(w._correction_params(), enabled=True),
            *w._strain_measure_params(), w._result_strain_measure())


def _display_correction(w, raw):
    """The call the display's correction worker makes for one frame."""
    params, step, sigma, window, lam, source = _correction_args(w)
    return apply_correction_to_result(raw, params, step, displacement_smoothing_sigma=sigma,
                                      strain_window=window, disp_reg_lambda=lam, measure=source)


def _display_conversion(w, base, measure):
    """The call the display's finite-strain worker makes for one frame."""
    step, sigma, window, lam = w._strain_measure_params()
    source = w._result_strain_measure()
    return recompute_result_strain_measure(
        base, measure, step=step, displacement_smoothing_sigma=sigma, strain_window=window,
        disp_reg_lambda=lam, source_measure=source, force_recompute=measure == source)


def _install_completed(w, frames, corrected=None):
    corrected = [_display_correction(w, raw) for raw in frames] if corrected is None else corrected
    w._subset_dialog_corrected_cache = (w._corrected_dialog_cache_key(frames), corrected)
    return corrected


def _collect(w, frames, *, state="corrected", has_strain=True, measure=None):
    """The reuse request _export_subset_csv makes for these settings."""
    params, step, sigma, window, lam, source = _correction_args(w)
    measure = measure or w._strain_measure()
    force = has_strain and w._strain_recompute_required(measure)
    return collect_export_reuse(
        w, frames,
        correction=(correction_settings(params, step, sigma, window, lam, source)
                    if state == "corrected"
                    or (state == "filtered" and w._correction_params().enabled) else None),
        strain=(strain_settings(measure, step, sigma, window, lam, source, force)
                if has_strain and state != "filtered" and (measure != source or force)
                else None))


def _subset_export(w, path, frames, *, reuse=None, state="corrected", components=ORDER,
                   tfilter=None, fps=0.0):
    params, step, sigma, window, lam, source = _correction_args(w)
    measure = w._strain_measure()
    worker = aw._SubsetCsvExportWorker(
        out_path=str(path), results=frames, correction_params=w._correction_params(),
        step_size=step, displacement_smoothing_sigma=sigma, strain_window=window,
        disp_reg_lambda=lam, mode="strain", components=components, export_state=state,
        tfilter_params=tfilter, fps=fps, strain_measure=measure, source_measure=source,
        force_strain_recompute=w._strain_recompute_required(measure), reuse=reuse)
    failures = []
    worker.failed.connect(failures.append)
    worker.run()
    assert failures == []
    return Path(path).read_bytes()


class _Calls:
    def __init__(self, monkeypatch):
        self.correction = 0
        self.strain = 0
        real_correction = correction_module.apply_correction_to_result
        real_strain = aw.recompute_result_strain_measure

        def correction(*args, **kwargs):
            self.correction += 1
            return real_correction(*args, **kwargs)

        def strain(*args, **kwargs):
            self.strain += 1
            return real_strain(*args, **kwargs)

        monkeypatch.setattr(correction_module, "apply_correction_to_result", correction)
        monkeypatch.setattr(aw, "recompute_result_strain_measure", strain)


def _release_display_workers(w):
    w._corrected_worker = None
    w._corrected_worker_key = None
    w._strain_cache_worker = None
    w._strain_cache_worker_request = None


# ---------------------------------------------------------------------------
# 1. Per-subset CSV: complete, partial and no reuse write the same bytes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("post", [dict(), dict(sigma=1.5, strain_window=3, lam=10.0)],
                         ids=["analysis-settings", "changed-differentiation"])
@pytest.mark.parametrize("affine", [False, True], ids=["grid", "affine"])
def test_subset_csv_is_identical_with_complete_partial_and_no_reuse(
        main_window, monkeypatch, tmp_path, post, affine):
    w = main_window
    frames = _prepare_window(w, monkeypatch, _frames(affine=affine), **post)
    try:
        with single_blas():
            expected = _subset_export(w, tmp_path / "none.csv", frames)
            corrected = _install_completed(w, frames)
            grid_settings_changed = bool(post) and not affine
            if grid_settings_changed:
                # Same measure, changed differentiation: the display converts
                # the corrected series with force_recompute, as the export does.
                measure = w._strain_measure()
                for base in corrected:
                    key = (w._strain_result_identity(base), measure, w._strain_measure_params())
                    w._strain_measure_cache[key] = _display_conversion(w, base, measure)
            reuse = _collect(w, frames)
            assert reuse is not None
            assert all(a is b for a, b in zip(reuse.correction.values, corrected))
            assert (reuse.strain is not None) is grid_settings_changed
            calls = _Calls(monkeypatch)
            assert _subset_export(w, tmp_path / "complete.csv", frames, reuse=reuse) == expected
            assert calls.correction <= 4          # only the recalculated sample
            assert calls.strain <= (4 if grid_settings_changed else 0)
            monkeypatch.undo()

            # Partial: a running correction worker has finished every other frame.
            frames = _prepare_window(w, monkeypatch, frames, **post)
            w._subset_dialog_corrected_cache = None
            params, step, sigma, window, lam, source = _correction_args(w)
            worker = aw._CorrectedResultsWorker(
                results=list(frames), params=params, step_size=step, sigma=sigma,
                strain_window=window, disp_reg_lambda=lam, source_measure=source)
            for raw in frames[::2]:
                worker.queue.put(raw, _display_correction(w, raw))
            w._corrected_worker = worker
            w._corrected_worker_key = w._corrected_dialog_cache_key(frames)
            w._corrected_worker_cancel_requested = False
            w._pending_corrected_worker_request = None
            reuse = _collect(w, frames)
            assert [value is not None for value in reuse.correction.values] == [
                index % 2 == 0 for index in range(len(frames))]
            calls = _Calls(monkeypatch)
            assert _subset_export(w, tmp_path / "partial.csv", frames, reuse=reuse) == expected
            assert calls.correction <= len(frames) // 2 + 4
            monkeypatch.undo()

            frames = _prepare_window(w, monkeypatch, frames, **post)
            _release_display_workers(w)
            w._subset_dialog_corrected_cache = None
            assert _collect(w, frames) is None
    finally:
        _release_display_workers(w)


# ---------------------------------------------------------------------------
# 2. Any differing setting, input or library state disables reuse
# ---------------------------------------------------------------------------

_CHANGES = ["sigma", "step", "strain_window", "lambda", "threshold", "window", "degree",
            "mode", "epsilon", "generation", "source_measure", "results"]


@pytest.mark.parametrize("change", _CHANGES)
def test_a_cache_prepared_with_other_settings_is_not_reused(
        main_window, monkeypatch, tmp_path, change):
    w = main_window
    frames = _prepare_window(w, monkeypatch, _frames(count=4))
    with single_blas():
        _install_completed(w, frames)
        assert _collect(w, frames).correction is not None
        if change == "sigma":
            monkeypatch.setattr(w, "_displacement_smoothing_sigma_value", lambda: 0.5)
        elif change == "step":
            w._analysis_params = DICParameters(step_size=6)
        elif change == "strain_window":
            with QSignalBlocker(w._spin_strain_window):
                w._spin_strain_window.setValue(5)
        elif change == "lambda":
            monkeypatch.setattr(w, "_disp_reg_lambda_value", lambda: 3.0)
        elif change == "generation":
            w._results_generation += 1
        elif change == "source_measure":
            w._result_strain_measure_value = "green_lagrange"
        elif change == "results":
            frames = frames[1:] + frames[:1]
        else:
            current = w._correction_params()
            field, value = {"threshold": ("outlier_threshold", 3.5),
                            "window": ("polyfit_window", 3),
                            "degree": ("polyfit_degree", 1),
                            "mode": ("mode", "all_points"),
                            "epsilon": ("epsilon_px", 0.2)}[change]
            changed = dataclasses.replace(current, **{field: value})
            monkeypatch.setattr(w, "_correction_params", lambda: changed)
        reuse = _collect(w, frames)
        assert reuse is None or reuse.correction is None
        expected = _subset_export(w, tmp_path / "expected.csv", frames)
        calls = _Calls(monkeypatch)
        assert _subset_export(w, tmp_path / "actual.csv", frames, reuse=reuse) == expected
        assert calls.correction == len(frames)


def test_worker_ignores_reuse_for_other_arguments_or_other_frames(main_window, monkeypatch, tmp_path):
    w = main_window
    frames = _prepare_window(w, monkeypatch, _frames(count=4))
    with single_blas():
        _install_completed(w, frames)
        reuse = _collect(w, frames)
        expected = _subset_export(w, tmp_path / "expected.csv", frames)
        # The worker's own sigma differs from the snapshot's settings.
        monkeypatch.setattr(w, "_displacement_smoothing_sigma_value", lambda: 0.7)
        other = _subset_export(w, tmp_path / "other-expected.csv", frames)
        calls = _Calls(monkeypatch)
        assert _subset_export(w, tmp_path / "other.csv", frames, reuse=reuse) == other
        assert calls.correction == len(frames)
        monkeypatch.undo()
        frames = _prepare_window(w, monkeypatch, frames)
        # Equal content, different frame objects: identity is required.
        copies = [copy.deepcopy(raw) for raw in frames]
        calls = _Calls(monkeypatch)
        assert _subset_export(w, tmp_path / "copies.csv", copies, reuse=reuse) == expected
        assert calls.correction == len(frames)


def test_reuse_requires_single_threaded_blas(main_window, monkeypatch):
    w = main_window
    frames = _prepare_window(w, monkeypatch, _frames(count=3))
    with single_blas():
        _install_completed(w, frames)
        assert export_reuse.blas_is_single_threaded()
        assert _collect(w, frames) is not None
        monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
        assert _collect(w, frames) is None


def test_blas_thread_check_reports_the_loaded_libraries():
    with threadpool_limits(limits=1, user_api="blas"):
        assert export_reuse.blas_is_single_threaded()
    with threadpool_limits(limits=2, user_api="blas"):
        threads = [info["num_threads"] for info in threadpool_info() if info["user_api"] == "blas"]
        if not threads or max(threads) < 2:
            pytest.skip("this BLAS cannot run two threads")
        assert not export_reuse.blas_is_single_threaded()


def test_strain_reuse_policy(main_window, monkeypatch):
    w = main_window
    frames = _prepare_window(w, monkeypatch, _frames(count=3), sigma=1.0, strain_window=3)
    with single_blas():
        measure = w._strain_measure()
        sig = w._strain_measure_params()
        entries = []
        for raw in frames:
            entry = _display_conversion(w, raw, measure)
            w._strain_measure_cache[(w._strain_result_identity(raw), measure, sig)] = entry
            entries.append(entry)
        reuse = _collect(w, frames, state="raw")
        assert reuse.correction is None
        assert all(a is b for a, b in zip(reuse.strain.values, entries))
        # The float32 project-file seed is never reused, even via the session cache.
        w._loaded_strain_cache[("seed", 0)] = entries[0]
        assert _collect(w, frames, state="raw").strain.values[0] is None
        w._loaded_strain_cache.clear()
        # A carried-over field that is not the frame's own object disqualifies it.
        w._strain_measure_cache[(w._strain_result_identity(frames[1]), measure, sig)] = (
            dataclasses.replace(entries[1], correlation=entries[1].correlation.copy()))
        assert _collect(w, frames, state="raw").strain.values[1] is None
        # Another measure means another force_recompute: never reused.
        with QSignalBlocker(w._combo_strain_measure):
            w._combo_strain_measure.setCurrentIndex(
                w._combo_strain_measure.findData("green_lagrange"))
        assert _collect(w, frames, state="raw") is None


def test_worker_discards_all_reuse_when_a_recalculated_frame_differs(
        main_window, monkeypatch, tmp_path):
    w = main_window
    frames = _prepare_window(w, monkeypatch, _frames(count=5))
    with single_blas():
        expected = _subset_export(w, tmp_path / "expected.csv", frames)
        corrected = [_display_correction(w, raw) for raw in frames]
        damaged = corrected[0].exx.copy()
        damaged.reshape(-1)[7] = np.nextafter(damaged.reshape(-1)[7], np.inf)
        corrected[0] = dataclasses.replace(corrected[0], exx=damaged)
        _install_completed(w, frames, corrected)
        reuse = _collect(w, frames)
        assert reuse.correction.values[0] is corrected[0]
        calls = _Calls(monkeypatch)
        assert _subset_export(w, tmp_path / "actual.csv", frames, reuse=reuse) == expected
        # One check found the difference; every frame was then calculated in order.
        assert calls.correction == 1 + len(frames)


# ---------------------------------------------------------------------------
# Filtered state, snapshot lifetime and the export start functions
# ---------------------------------------------------------------------------

def test_filtered_export_reuses_only_the_correction(main_window, monkeypatch, tmp_path):
    from src.core import temporal_filter
    w = main_window
    frames = _prepare_window(w, monkeypatch, _frames(count=6))
    tfilter = TemporalFilterParameters(enabled=True, median_on=True, median_window=3)
    with single_blas():
        expected = _subset_export(w, tmp_path / "expected.csv", frames, state="filtered",
                                  tfilter=tfilter, fps=30.0)
        _install_completed(w, frames)
        reuse = _collect(w, frames, state="filtered")
        assert reuse.correction is not None and reuse.strain is None
        filtered = []
        real_filter = temporal_filter.apply_temporal_filter
        monkeypatch.setattr(temporal_filter, "apply_temporal_filter",
                            lambda *a, **k: filtered.append(1) or real_filter(*a, **k))
        calls = _Calls(monkeypatch)
        assert _subset_export(w, tmp_path / "actual.csv", frames, reuse=reuse,
                              state="filtered", tfilter=tfilter, fps=30.0) == expected
    assert filtered == [1] and calls.correction <= 4


def test_snapshot_keeps_its_values_after_the_display_changes(main_window, monkeypatch, tmp_path):
    w = main_window
    frames = _prepare_window(w, monkeypatch, _frames(count=4))
    with single_blas():
        expected = _subset_export(w, tmp_path / "expected.csv", frames)
        corrected = _install_completed(w, frames)
        before = [copy.deepcopy(value) for value in corrected]
        reuse = _collect(w, frames)
        assert isinstance(reuse.correction.values, tuple)
        # The display replaces its cache under other settings meanwhile.
        w._subset_dialog_corrected_cache = (("other",), [None] * len(frames))
        w._results_generation += 1
        assert _subset_export(w, tmp_path / "actual.csv", frames, reuse=reuse) == expected
    assert all(results_identical(a, b) for a, b in zip(corrected, before))


def _capture_worker(monkeypatch, name):
    captured = {}

    class _Signal:
        def connect(self, _slot):
            pass

    class _Worker:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.exported = self.failed = self.finished = _Signal()

        def start(self):
            pass

    monkeypatch.setattr(aw, name, _Worker)
    return captured


def _run_real(worker_class, request, **changes):
    worker = worker_class(**dict(request, **changes))
    failures = []
    worker.failed.connect(failures.append)
    worker.run()
    assert failures == []


def test_export_start_functions_pass_the_matching_reuse(main_window, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog
    real_subset = aw._SubsetCsvExportWorker
    w = main_window
    frames = _prepare_window(w, monkeypatch, _frames(count=3), sigma=1.0, strain_window=3)
    w._analysis_preset_snapshot = {"frame_start": 4, "frame_step": 2}
    monkeypatch.setattr(w, "_begin_io_busy", lambda *_a, **_k: None)
    monkeypatch.setattr(w, "_ask_subset_csv_options", lambda **_k: ("corrected", ORDER))
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *_a, **_k: (str(tmp_path / "out.csv"), "CSV"))
    try:
        with single_blas():
            corrected = _install_completed(w, frames)
            captured = _capture_worker(monkeypatch, "_SubsetCsvExportWorker")
            w._export_subset_csv()
            w._io_thread = None
            reuse = captured.pop("reuse")
            captured.pop("parent")
            assert isinstance(reuse, ExportReuse)
            assert all(a is b for a, b in zip(reuse.correction.values, corrected))
            for name, value in (("none", None), ("reuse", reuse)):
                _run_real(real_subset, captured, out_path=str(tmp_path / f"{name}.csv"),
                          reuse=value)
            assert (tmp_path / "reuse.csv").read_bytes() == (tmp_path / "none.csv").read_bytes()

        captured = _capture_worker(monkeypatch, "_SubsetCsvExportWorker")
        monkeypatch.setattr(export_reuse, "blas_is_single_threaded", lambda: False)
        w._export_subset_csv()
        w._io_thread = None
        assert captured["reuse"] is None
    finally:
        w._io_thread = None


# ---------------------------------------------------------------------------
# 3. The real display child and the export calculation agree bit for bit
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def display_service(tmp_path_factory):
    service = DisplayPreparationService(
        tmp_path_factory.mktemp("export-reuse-display"), memory_budget_bytes=256 * 1024 ** 2)
    yield service
    service.close()


def _in_export_thread(function):
    """Calculate like the export worker: another thread, one BLAS thread, all OpenCV threads."""
    box = {}

    def run():
        previous = cv2.getNumThreads()
        cv2.setNumThreads(os.cpu_count() or 1)
        try:
            with single_blas():
                box["blas"] = [info["num_threads"] for info in threadpool_info()
                               if info["user_api"] == "blas"]
                box["value"] = function()
        except BaseException as exc:  # pragma: no cover - reported by the assertion below
            box["error"] = exc
        finally:
            cv2.setNumThreads(previous)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert "error" not in box, box.get("error")
    assert box["blas"] and set(box["blas"]) == {1}
    return box["value"]


_CHILD_CASES = [
    ("grid", CorrectionParameters(enabled=True), dict(), "engineering"),
    ("grid", CorrectionParameters(enabled=True, mode="all_points", polyfit_degree=3,
                                  polyfit_window=3), dict(), "engineering"),
    ("grid", CorrectionParameters(enabled=True, mode="all_points", polyfit_window=8),
     dict(displacement_smoothing_sigma=1.5, strain_window=5, disp_reg_lambda=10.0), "green_lagrange"),
    ("affine", CorrectionParameters(enabled=True, polyfit_degree=3, polyfit_window=3),
     dict(displacement_smoothing_sigma=0.8, strain_window=3), "green_lagrange"),
    ("affine", CorrectionParameters(enabled=True, mode="all_points", polyfit_degree=3,
                                    polyfit_window=3), dict(), "true"),
    ("mudic", CorrectionParameters(enabled=True, outlier_threshold=1.5),
     dict(displacement_smoothing_sigma=1.0, strain_window=3, disp_reg_lambda=2.0), "engineering"),
]


@pytest.mark.parametrize("kind,params,post,measure", _CHILD_CASES)
def test_display_child_results_equal_the_export_calculation(display_service, kind, params,
                                                            post, measure):
    # 89 x 219 points, the reported S9 grid: large enough for threaded BLAS
    # kernels. Few missing points keep the all-point partial-window fits short.
    frames = [_frame(index, shape=(89, 219), affine=kind != "grid",
                     backend="muDIC/Global" if kind == "mudic" else "OpenCV/ICGN", seed=21,
                     outlier_fraction=0.01, missing_fraction=0.002)
              for index in range(2)]
    settings = dict(params=params, step_size=5, measure=measure, **post)
    for index, raw in enumerate(frames):
        child = display_service.prepare(
            raw, operation="correction", settings=settings,
            series_key=("export-identity", kind, repr(params), repr(post), measure),
            frame_index=index, frame_count=len(frames)).result
        direct = _in_export_thread(lambda: apply_correction_to_result(
            raw, params, 5, post.get("displacement_smoothing_sigma", 0.0),
            strain_window=post.get("strain_window", 1),
            disp_reg_lambda=post.get("disp_reg_lambda", 0.0), measure=measure))
        assert results_identical(child, direct), (kind, index)
        # The correction really changed values (the outliers were replaced).
        assert not np.array_equal(child.displacements, raw.displacements, equal_nan=True)
        for target in ("green_lagrange", measure):
            force = target == measure
            strain = dict(measure=target, step=5, source_measure=measure,
                          force_recompute=force, **post)
            converted = display_service.prepare(
                direct, operation="strain", settings=strain,
                series_key=("export-identity-strain", kind, target, index)).result
            expected = _in_export_thread(lambda: recompute_result_strain_measure(
                direct, target, step=5,
                displacement_smoothing_sigma=post.get("displacement_smoothing_sigma", 0.0),
                strain_window=post.get("strain_window", 1),
                disp_reg_lambda=post.get("disp_reg_lambda", 0.0),
                source_measure=measure, force_recompute=force))
            assert results_identical(converted, expected), (kind, index, target)
    assert display_service.child_pid not in (None, os.getpid())


def test_child_prepared_series_exports_identical_files(main_window, monkeypatch, tmp_path,
                                                       display_service):
    """End to end with read-only shared values from the real child process."""
    w = main_window
    frames = _prepare_window(w, monkeypatch, _frames(count=4, shape=(30, 40)),
                             sigma=1.0, strain_window=3)
    params, step, sigma, window, lam, source = _correction_args(w)
    settings = dict(params=params, step_size=step, displacement_smoothing_sigma=sigma,
                    strain_window=window, disp_reg_lambda=lam, measure=source)
    with single_blas():
        expected_csv = _subset_export(w, tmp_path / "expected.csv", frames)
        corrected = [display_service.prepare(
            raw, operation="correction", settings=settings, series_key=("export-e2e", id(w)),
            frame_index=index, frame_count=len(frames)).result
            for index, raw in enumerate(frames)]
        assert not corrected[0].displacements.flags.writeable
        _install_completed(w, frames, corrected)
        reuse = _collect(w, frames)
        assert all(a is b for a, b in zip(reuse.correction.values, corrected))
        calls = _Calls(monkeypatch)
        assert _subset_export(w, tmp_path / "reuse.csv", frames, reuse=reuse) == expected_csv
    assert calls.correction <= 4


def test_prepared_series_without_reuse_keeps_the_call_order():
    seen = []
    frames = _frames(count=3, shape=(4, 5))
    out = export_reuse.prepared_series(frames, None, ("correction",),
                                       lambda r: seen.append(r) or r, compared=("displacements",))
    assert out == frames and seen == frames
    reuse = SeriesReuse(settings=("other",), sources=tuple(frames), values=tuple(frames))
    seen.clear()
    export_reuse.prepared_series(frames, reuse, ("correction",),
                                 lambda r: seen.append(r) or r, compared=("displacements",))
    assert seen == frames
