"""Native input, fallback notices and provenance through actual batch routes."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from tests.native_input_support import speckle_series, write_tiff_folder
from src.core.analysis_input import (
    analysis_dtype_stop_warning,
    analysis_input_notice,
    batch_analysis_input_notice,
    bright_outlier_notice,
    nonfinite_total_warning,
    plan_analysis_input,
    reference_dtype_error_message,
)
from src.core.dic_engine import DICEngine, DICParameters
from src.core.io_handler import AnalysisFrameDtypeError, ImageLoader, ProjectFile
from src.core.reference_builder import ReferenceFrameConfig
from src.gui import batch_panel
from src.gui.app_window import AnalysisThread
from src.i18n import tr


@pytest.fixture(autouse=True)
def _restore_runtime_settings(app):
    """Batch workers set process-wide OpenCV and BLAS limits."""
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    threads = cv2.getNumThreads()
    interrupt_handler = signal.getsignal(signal.SIGINT)
    try:
        yield
    finally:
        cv2.setNumThreads(threads)
        signal.signal(signal.SIGINT, interrupt_handler)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _frames(dtype="float32", *, count=4, width=128, height=96):
    reference, targets = speckle_series(
        20261008, width, height,
        [(0.3 * k, 0.1 * k) for k in range(1, count)],
    )
    if dtype == "uint8":
        return [np.clip(np.rint(110 + 40 * b), 0, 255).astype(np.uint8)
                for b in [reference, *targets]]
    return [np.float32(3.0 + 0.1 * b) for b in [reference, *targets]]


def _params(**overrides):
    values = dict(subset_size=15, step_size=8, search_range=6)
    values.update(overrides)
    return DICParameters(**values)


def _job(folder, count):
    return batch_panel.BatchJob(
        path=folder, fps=30.0, start_frame=0, end_frame=count,
        step=1, n_source_frames=count,
    )


def _run_worker(folder, save_root, count, params=None, config=None, roi=None):
    save_root.mkdir()
    return batch_panel._run_one_job_in_subprocess(
        {"path": str(folder), "n_source_frames": count, "start_frame": 0,
         "end_frame": count, "step": 1, "fps": 30.0},
        batch_panel._params_to_picklable_dict(params or _params()),
        str(save_root), None, False, False,
        config.to_dict() if config else None, 1, roi=roi,
    )


def _load_success(outcome):
    assert outcome["status"] == "ok", outcome
    return ProjectFile.load(outcome["project_dir"])


def _assert_bytes_equal(left, right, fields=("u", "v")):
    assert len(left) == len(right)
    for first, second in zip(left, right):
        for field in fields:
            a, b = np.asarray(getattr(first, field)), np.asarray(getattr(second, field))
            assert a.dtype == b.dtype
            assert a.shape == b.shape
            assert a.tobytes() == b.tobytes(), field


def test_batch_float32_native_record(tmp_path):
    folder = tmp_path / "float-input"
    write_tiff_folder(folder, _frames())
    outcome = _run_worker(folder, tmp_path / "saved", 4)
    record = _load_success(outcome).preset["input_intensity_conversion"]
    assert record["analysis_input_mode"] == "native"
    assert record["source_dtype"] == "float32"
    scale = record["engine_intensity_scale"]
    assert scale != 1.0 and scale > 0.0
    assert np.log2(scale).is_integer()
    assert outcome["warning"] == ""
    with zipfile.ZipFile(outcome["project_dir"]) as archive:
        assert "intensity_mode" not in archive.read("project.json").decode("utf-8")


def test_batch_ghost_removal_legacy_with_warning(tmp_path):
    folder = tmp_path / "float-input"
    write_tiff_folder(folder, _frames())
    params = _params(preprocess_static_layer=True)
    outcome = _run_worker(folder, tmp_path / "saved", 4, params)
    record = _load_success(outcome).preset["input_intensity_conversion"]
    assert record["analysis_input_mode"] == "legacy_uint8"
    assert record["legacy_reason_codes"] == ["ghost_removal"]
    plan = plan_analysis_input(
        source_dtype="float32", reference_source_dtype=None,
        params=params, sequence_dtypes=("float32",) * 3,
    )
    assert analysis_input_notice(plan) in outcome["warning"]


def test_batch_equals_single_on_float32(tmp_path):
    folder = tmp_path / "float-input"
    write_tiff_folder(folder, _frames())
    outcome = _run_worker(folder, tmp_path / "worker", 4)
    worker_results = _load_success(outcome).results
    save_root = tmp_path / "serial"
    save_root.mkdir()
    thread = batch_panel.BatchAnalysisThread(
        jobs=[_job(folder, 4)], params=_params(), save_root=save_root,
        export_strain=False, export_displacement=False,
    )
    errors, finished = [], []
    thread.job_error.connect(lambda i, message: errors.append((i, message)))
    thread.job_finished.connect(lambda i, path: finished.append((i, path)))
    thread._run_serial()
    assert errors == []
    assert len(finished) == 1
    serial_results = ProjectFile.load(finished[0][1]).results
    loader = ImageLoader.from_folder(str(folder))
    try:
        single = AnalysisThread(loader, _params())
        single_errors = []
        single.error.connect(single_errors.append)
        single.run()
        assert single_errors == []
        assert len(single.results) == 3
        _assert_bytes_equal(worker_results, serial_results)
        _assert_bytes_equal(worker_results, single.results)
    finally:
        loader.close()


def test_batch_uint8_results_unchanged(tmp_path):
    folder = tmp_path / "uint8-input"
    write_tiff_folder(folder, _frames("uint8"))
    outcome = _run_worker(folder, tmp_path / "saved", 4)
    project = _load_success(outcome)
    record = project.preset["input_intensity_conversion"]
    assert record["analysis_input_mode"] == "native"
    assert record["source_dtype"] == "uint8"
    assert record["engine_intensity_stage"] == "after_preprocess"
    assert record["engine_intensity_offset"] == 110.0
    assert record["engine_intensity_scale"] == 1.0
    loader = ImageLoader.from_folder(str(folder))
    engine = DICEngine(_params())
    try:
        frames = loader.frames()
        engine.set_reference_image(next(frames))
        expected = [engine.process_frame(frame) for frame in frames]
        _assert_bytes_equal(project.results, expected, ("u", "v", "correlation"))
    finally:
        engine.close()
        loader.close()


def test_batch_dtype_change_mid_sequence_saves_partial_project(tmp_path):
    folder = tmp_path / "mixed-input"
    frames = _frames(count=6)
    frames[3] = frames[3].astype(np.uint16)
    write_tiff_folder(folder, frames)
    outcome = _run_worker(folder, tmp_path / "saved", 6)
    project = _load_success(outcome)
    assert outcome["n_frames"] == 2
    stop = {"frame_index": 3, "expected_dtype": "float32", "found_dtype": "uint16"}
    assert analysis_dtype_stop_warning(stop, 2) in outcome["warning"]
    assert project.preset["input_intensity_conversion"]["dtype_change_stop"] == stop
    assert len(project.results) == 2


def test_batch_reference_range_with_other_dtype_fails_job(tmp_path):
    folder = tmp_path / "mixed-reference"
    frames = _frames(count=6)
    frames[1] = frames[1].astype(np.uint16)
    write_tiff_folder(folder, frames)
    config = ReferenceFrameConfig(enabled=True, n_frames=2, start_offset=0)
    outcome = _run_worker(folder, tmp_path / "saved", 6, config=config)
    assert outcome["status"] == "failed"
    expected = reference_dtype_error_message(AnalysisFrameDtypeError(1, "float32", "uint16"))
    assert outcome["message"] == expected
    assert not list((tmp_path / "saved").glob("*.dicproj"))


def test_batch_nonfinite_total_in_warning(tmp_path):
    folder = tmp_path / "nonfinite-input"
    frames = _frames()
    frames[0][0, :2] = np.nan
    frames[2][0, 0] = np.inf
    write_tiff_folder(folder, frames)
    outcome = _run_worker(folder, tmp_path / "saved", 4)
    project = _load_success(outcome)
    counts = {"nan": 2, "positive_infinity": 1, "negative_infinity": 0, "frames": 2}
    assert nonfinite_total_warning(counts) in outcome["warning"]
    assert project.preset["input_intensity_conversion"]["nonfinite_replaced_pixels"] == counts


@pytest.mark.parametrize("route", ["worker", "serial"])
def test_batch_bright_outliers_in_warning_and_record(tmp_path, route):
    folder = tmp_path / "bright-input"
    frames = _frames()
    height = 30 * float(frames[0].std())
    for x, y in ((60, 40), (70, 50), (80, 60)):
        frames[0][y, x] += height
    # The scanned frames also exercise the replacement counts before iteration.
    frames[0][0, 0] = np.nan
    frames[1][0, 0] = np.inf
    frames[3][0, 0] = -np.inf
    write_tiff_folder(folder, frames)
    if route == "worker":
        outcome = _run_worker(folder, tmp_path / "saved", 4)
        project = _load_success(outcome)
        warning = outcome["warning"]
    else:
        save_root = tmp_path / "saved"
        save_root.mkdir()
        thread = batch_panel.BatchAnalysisThread(
            jobs=[_job(folder, 4)], params=_params(), save_root=save_root,
            export_strain=False, export_displacement=False,
        )
        errors, finished, warnings = [], [], []
        thread.job_error.connect(lambda i, message: errors.append((i, message)))
        thread.job_finished.connect(lambda i, path: finished.append((i, path)))
        thread.job_warning.connect(lambda i, message: warnings.append((i, message)))
        thread._run_serial()
        assert errors == []
        assert len(finished) == 1
        project = ProjectFile.load(finished[0][1])
        warning = "\n".join(message for _, message in warnings)
    record = project.preset["input_intensity_conversion"]
    scan = record["bright_outlier_scan"]
    assert scan["max_count"] == 3
    assert scan["max_count_index"] == 0
    assert warning.count(bright_outlier_notice(scan)) == 1
    assert len(project.results) == 3
    counts = {"nan": 1, "positive_infinity": 1, "negative_infinity": 1, "frames": 3}
    assert record["nonfinite_replaced_pixels"] == counts
    assert warning.index(nonfinite_total_warning(counts)) < warning.index(bright_outlier_notice(scan))


def test_batch_prestart_notice_counts_jobs(tmp_path, monkeypatch):
    folders = [tmp_path / "float-input", tmp_path / "uint8-input"]
    for folder, dtype in zip(folders, ("float32", "uint8")):
        write_tiff_folder(folder, _frames(dtype))
    messages = []
    monkeypatch.setattr(
        batch_panel.QMessageBox, "information",
        lambda _parent, title, message: messages.append((title, message)),
    )
    monkeypatch.setattr(batch_panel.BatchAnalysisThread, "start", lambda _self: None)
    for ghost_enabled in (True, False):
        messages.clear()
        params = _params(preprocess_static_layer=ghost_enabled)
        panel = batch_panel.BatchAnalysisPanel(params_provider=lambda: params)
        try:
            for folder in folders:
                job = _job(folder, 4)
                panel._jobs.append(job)
                panel._append_row(job)
            panel._edit_output.setText(str(tmp_path / f"saved-{ghost_enabled}"))
            panel._edit_csv.clear()
            panel._toggle_batch()
            assert panel._thread is not None
            if ghost_enabled:
                plans = [plan_analysis_input(
                    source_dtype=dtype, reference_source_dtype=None,
                    params=params, sequence_dtypes=(dtype,) * 3,
                ) for dtype in ("float32", "uint8")]
                assert messages == [(tr("解析入力"), batch_analysis_input_notice(plans))]
                assert "1 件" in messages[0][1]
            else:
                assert messages == []
        finally:
            # The held worker never ran; clear panel ownership before closing.
            with monkeypatch.context() as patcher:
                patcher.setattr(panel, "_thread", None)
                panel.close()
            panel.deleteLater()


def test_batch_native_high_bit_required_reaches_the_runtime_check(tmp_path, monkeypatch):
    from src.core import gpu_execution as ge
    calls = []
    def probe(*args, **kwargs):
        calls.append(1)
        return ge.GPUPreflightStatus(False, ge.gpu_reason_body("gpu_runtime_missing", {}), reason_key="gpu_runtime_missing")
    monkeypatch.setattr(ge, "probe_gpu_runtime", probe)
    folder = tmp_path / "float-input"
    write_tiff_folder(folder, _frames(width=200, height=160))
    params = _params(subset_size=17, search_range=50)
    params.extra["gpu_execution"] = {
        "schema_version": 1, "mode": "required", "numerical_mode": "fast",
        "fused_threads": 512,
    }
    save_root = tmp_path / "saved"
    save_root.mkdir()
    thread = batch_panel.BatchAnalysisThread(
        jobs=[_job(folder, 4)], params=params, save_root=save_root,
        export_strain=False, export_displacement=False,
    )
    errors, finished = [], []
    thread.job_error.connect(lambda i, message: errors.append((i, message)))
    thread.job_finished.connect(lambda i, path: finished.append((i, path)))
    thread._run_serial()
    expected = tr("{reason} GPU必須のため解析を開始しません。").format(reason=tr("このPCにはGPU用の実行環境がありません。"))
    assert calls == [1]
    assert errors == [(0, expected)]
    assert finished == []
    assert not list(save_root.glob("*.dicproj"))


def _scope_case(tmp_path, *, separate_reference, inside):
    frames = [frame.astype(np.float64) for frame in _frames(count=3)]
    folder = tmp_path / "scoped-analysis"
    for frame in frames:
        frame[2, 2] = 1e300
    config = None
    if separate_reference:
        reference = tmp_path / "scoped-reference"
        ref_frames = [frames[0].copy(), frames[0].copy()]
        if inside:
            for frame in ref_frames:
                frame[30, 30] = 1e300
        write_tiff_folder(reference, ref_frames)
        config = ReferenceFrameConfig(
            enabled=True, use_range=True, source_path=str(reference),
            ref_start=0, ref_end=2,
        )
    elif inside:
        for frame in frames:
            frame[30, 30] = 1e300
    write_tiff_folder(folder, frames)
    return folder, config


def _run_scoped_single(folder, params, roi, config):
    loader = ImageLoader.from_folder(str(folder))
    try:
        thread = AnalysisThread(loader, params, roi=roi, ref_config=config)
        errors = []
        thread.error.connect(errors.append)
        thread.run()
        assert loader.analysis_intensity_region is None
        return thread.results, errors
    finally:
        loader.close()


@pytest.mark.parametrize("route", ["worker", "serial"])
@pytest.mark.parametrize("separate_reference", [False, True])
@pytest.mark.parametrize("inside", [False, True])
def test_batch_float64_range_matches_single_before_first_native_read(
    tmp_path, monkeypatch, route, separate_reference, inside,
):
    """The actual entry paths bind the scope before reading either source."""
    folder, config = _scope_case(
        tmp_path, separate_reference=separate_reference, inside=inside,
    )
    params = _params(subset_size=11, search_range=4, step_size=12, n_workers=1)
    roi = (16, 16, 72, 48)
    expected_region = (7, 7, 90, 66)  # ROI plus subset half-width 5 and search 4.
    single_results, single_errors = _run_scoped_single(folder, params, roi, config)
    assert bool(single_errors) is inside
    reads, changes, closed = [], [], []
    real_native = ImageLoader._native_frame
    real_set = ImageLoader.set_analysis_intensity_region
    real_close = ImageLoader.close

    def observed_native(loader, decoded, index):
        reads.append((str(loader.source_path), loader.analysis_intensity_region))
        assert loader.analysis_intensity_region == expected_region
        return real_native(loader, decoded, index)

    def observed_set(loader, region):
        changes.append((loader, region))
        return real_set(loader, region)

    def observed_close(loader):
        closed.append((loader, loader.analysis_intensity_region))
        return real_close(loader)

    monkeypatch.setattr(ImageLoader, "_native_frame", observed_native)
    monkeypatch.setattr(ImageLoader, "set_analysis_intensity_region", observed_set)
    monkeypatch.setattr(ImageLoader, "close", observed_close)
    save_root = tmp_path / "batch-results"
    if route == "worker":
        outcome = _run_worker(folder, save_root, 3, params, config, roi)
        errors = [outcome["message"]] if outcome["status"] == "failed" else []
        results = [] if errors else _load_success(outcome).results
    else:
        save_root.mkdir()
        thread = batch_panel.BatchAnalysisThread(
            jobs=[_job(folder, 3)], params=params, save_root=save_root,
            export_strain=False, export_displacement=False,
            ref_config=config, roi=roi,
        )
        errors, finished = [], []
        thread.job_error.connect(lambda _index, message: errors.append(message))
        thread.job_finished.connect(lambda _index, path: finished.append(path))
        thread._run_serial()
        results = [] if errors else ProjectFile.load(finished[0]).results
    assert bool(errors) is inside
    assert reads and changes
    main_loader = changes[0][0]
    assert changes[0][1] == expected_region
    assert changes[-1] == (main_loader, None)
    assert (main_loader, None) in closed
    assert main_loader.analysis_intensity_region is None
    if separate_reference:
        reference_reads = [region for path, region in reads
                           if Path(path) == Path(config.source_path)]
        assert reference_reads and all(r == expected_region for r in reference_reads)
        assert any(loader is not main_loader for loader, _region in closed)
    if inside:
        assert not list(save_root.glob("*.dicproj"))
    else:
        assert len(results) == (3 if separate_reference else 2)
        _assert_bytes_equal(results, single_results, ("u", "v", "correlation"))


@pytest.mark.parametrize("inside", [False, True])
def test_spawned_batch_worker_float64_range_matches_single(tmp_path, inside):
    """Exercise Windows spawn serialization and the separate-reference reader."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    folder, config = _scope_case(tmp_path, separate_reference=True, inside=inside)
    params = _params(subset_size=11, search_range=4, step_size=12, n_workers=1)
    roi = (16, 16, 72, 48)
    single_results, single_errors = _run_scoped_single(folder, params, roi, config)
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        outcome = pool.submit(
            _run_worker, folder, tmp_path / "spawned", 3, params, config, roi,
        ).result(timeout=60)
    assert bool(single_errors) is inside
    assert (outcome["status"] == "failed") is inside
    if inside:
        assert not list((tmp_path / "spawned").glob("*.dicproj"))
    else:
        results = _load_success(outcome).results
        assert len(results) == 3
        _assert_bytes_equal(results, single_results, ("u", "v", "correlation"))


@pytest.mark.parametrize("route", ["worker", "serial"])
@pytest.mark.parametrize("dtype,ghost,expected_mode", [
    ("uint8", False, "native"), ("float32", True, "legacy_uint8"),
])
def test_batch_non_native_engine_paths_clear_key_and_skip_scan(
    tmp_path, monkeypatch, route, dtype, ghost, expected_mode,
):
    folder = tmp_path / "non-native-engine-input"
    write_tiff_folder(folder, _frames(dtype))
    params = _params(preprocess_static_layer=ghost,
                     extra={"intensity_mode": "native"})
    seen_keys = []
    real_init = DICEngine.__init__

    def observe_init(self, engine_params=None, **kwargs):
        seen_keys.append(dict(engine_params.extra))
        assert "intensity_mode" not in engine_params.extra
        return real_init(self, engine_params, **kwargs)

    def unexpected_scan(*_args, **_kwargs):
        pytest.fail("uint8 and legacy input must not scan bright outliers")

    monkeypatch.setattr(DICEngine, "__init__", observe_init)
    monkeypatch.setattr(batch_panel, "scan_bright_outliers", unexpected_scan)
    save_root = tmp_path / "saved"
    if route == "worker":
        project = _load_success(_run_worker(folder, save_root, 4, params))
    else:
        save_root.mkdir()
        thread = batch_panel.BatchAnalysisThread(
            jobs=[_job(folder, 4)], params=params, save_root=save_root,
            export_strain=False, export_displacement=False,
        )
        errors, finished = [], []
        thread.job_error.connect(lambda _i, message: errors.append(message))
        thread.job_finished.connect(lambda _i, path: finished.append(path))
        thread._run_serial()
        assert errors == [] and len(finished) == 1
        project = ProjectFile.load(finished[0])
    assert seen_keys
    assert len(project.results) == 3
    record = project.preset["input_intensity_conversion"]
    assert record["analysis_input_mode"] == expected_mode
    assert record["bright_outlier_scan"] is None
