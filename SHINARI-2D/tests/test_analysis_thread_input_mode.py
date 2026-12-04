"""Native analysis input contracts through AnalysisThread and the main window."""

from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import tifffile
from PySide6.QtWidgets import QMessageBox

from tests.native_input_support import (
    make_blobs,
    render_translation,
    speckle_series,
    write_multipage_tiff,
    write_png_folder,
    write_tiff_folder,
)
from src.core.analysis_input import (
    analysis_dtype_stop_warning,
    analysis_input_notice,
    bright_outlier_notice,
    nonfinite_first_frame_notice,
    plan_analysis_input_for_loader,
    reference_dtype_error_message,
)
from src.core.dic_engine import DICEngine, DICParameters
from src.core.io_handler import AnalysisFrameDtypeError, ImageLoader, ProjectFile
from src.core.reference_builder import ReferenceFrameConfig
from src.gui.app_window import AnalysisThread
from src.gui.imaging_panel import record_input_intensity_conversion
from src.gui.ui_profile import UiProfile
from src.i18n import tr


@pytest.fixture(autouse=True)
def _qt_application(app):
    """Keep Qt signal owners alive while run() is invoked synchronously."""
    yield


@pytest.fixture
def make_loader():
    loaders = []

    def create(path):
        loader = (ImageLoader.from_folder(str(path)) if path.is_dir()
                  else ImageLoader.from_video(str(path)))
        loaders.append(loader)
        return loader

    yield create
    for loader in loaders:
        loader.close()


def _frames(dtype="float32", *, count=4, width=128, height=96):
    reference, targets = speckle_series(
        20261008, width, height,
        [(0.3 * k, 0.1 * k) for k in range(1, count)],
    )
    patterns = [reference, *targets]
    if dtype == "uint16":
        return [np.clip(np.rint(2000 + 600 * b), 0, 65535).astype(np.uint16)
                for b in patterns]
    if dtype == "uint8":
        return [np.clip(np.rint(110 + 40 * b), 0, 255).astype(np.uint8)
                for b in patterns]
    return [np.float32(3.0 + 0.1 * b) for b in patterns]


def _params(**overrides):
    values = dict(subset_size=15, step_size=8, search_range=6)
    values.update(overrides)
    return DICParameters(**values)


def _run(loader, params=None, *, config=None, roi=None):
    thread = AnalysisThread(loader, params or _params(), roi=roi, ref_config=config)
    events = {"errors": [], "done": [], "frames": [], "frame_results": [], "status": [], "notices": []}
    thread.error.connect(events["errors"].append)
    thread.analysis_done.connect(events["done"].append)
    thread.frame_ready.connect(lambda frame, _result: events["frames"].append(frame.copy()))
    thread.frame_ready.connect(lambda _frame, result: events["frame_results"].append(result))
    thread.status.connect(events["status"].append)
    thread.input_notice.connect(events["notices"].append)
    thread.run()
    return thread, events


def _assert_complete(thread, events, count=3):
    assert events["errors"] == []
    assert events["done"] == [True]
    assert len(thread.results) == count


def test_float32_runs_on_native_values(tmp_path, make_loader):
    folder = tmp_path / "float-input"
    write_tiff_folder(folder, _frames())
    thread, events = _run(make_loader(folder))
    _assert_complete(thread, events)
    assert thread.input_plan.mode == "native"
    assert thread.reference_frame.dtype == np.float32
    assert np.array_equal(thread.reference_frame, tifffile.imread(folder / "frame000.tif"))
    assert events["frames"] and all(frame.dtype == np.uint8 for frame in events["frames"])
    expected_display = make_loader(folder).get_frame(0)
    assert np.array_equal(thread.reference_display_frame, expected_display)
    assert all(np.isfinite(result.u).any() and np.isfinite(result.v).any()
               for result in thread.results)
    assert thread._params.extra["intensity_mode"] == "native"
    scale = thread.engine_intensity_record[1]
    assert scale > 0 and scale != 1.0 and np.log2(scale).is_integer()


def test_uint16_multipage_runs_on_native_values(tmp_path, make_loader):
    path = tmp_path / "uint16.tif"
    frames = _frames("uint16")
    write_multipage_tiff(path, frames)
    thread, events = _run(make_loader(path))
    _assert_complete(thread, events)
    assert thread.input_plan.mode == "native"
    assert np.array_equal(thread.reference_frame, frames[0].astype(np.float32))


def test_ghost_removal_keeps_legacy_uint8(tmp_path, make_loader):
    folder = tmp_path / "float-input"
    write_tiff_folder(folder, _frames())
    thread, events = _run(make_loader(folder), _params(preprocess_static_layer=True))
    _assert_complete(thread, events)
    assert thread.input_plan.mode == "legacy_uint8"
    assert thread.input_plan.reason_codes == ("ghost_removal",)
    assert thread.reference_frame.dtype == np.uint8
    assert "intensity_mode" not in thread._params.extra
    notice = analysis_input_notice(thread.input_plan).split("\n")[0]
    assert events["status"].count(notice) == 1


def test_retired_lucas_kanade_emits_error_without_float_input_results(tmp_path, make_loader):
    folder = tmp_path / "float-input"
    write_tiff_folder(folder, _frames())
    thread, events = _run(make_loader(folder), _params(method="OpticalFlow"))
    assert len(events["errors"]) == 1
    assert "Lucas-Kanade" in events["errors"][0]
    assert not thread.results
    assert all(result is None for result in events["frame_results"])
    assert True not in events["done"]
    assert thread._params.method == "OpticalFlow"


def test_native_key_is_cleared_for_uint8(tmp_path, make_loader):
    folder = tmp_path / "uint8-input"
    write_png_folder(folder, _frames("uint8"))
    params = _params()
    params.extra["intensity_mode"] = "native"
    thread, events = _run(make_loader(folder), params)
    _assert_complete(thread, events)
    assert thread.input_plan.mode == "native"
    assert "intensity_mode" not in thread._params.extra
    frames = make_loader(folder).frames()
    engine = DICEngine(_params())
    try:
        engine.set_reference_image(next(frames))
        expected = [engine.process_frame(frame) for frame in frames]
        for actual, original in zip(thread.results, expected):
            for name in ("u", "v", "correlation"):
                a, b = getattr(actual, name), getattr(original, name)
                assert a.dtype == b.dtype and a.shape == b.shape
                assert a.tobytes() == b.tobytes()
    finally:
        engine.close()


def test_fake_loader_without_new_methods():
    class Loader:
        def frames(self):
            yield from frames

        def total_frames(self):
            return len(frames)

    frames = _frames("uint8")
    loader = Loader()
    thread, events = _run(loader)
    _assert_complete(thread, events)
    assert thread.input_plan.mode == "native"
    assert "intensity_mode" not in thread._params.extra
    preset = {}
    record_input_intensity_conversion(preset, loader, plan=thread.input_plan)
    assert "input_intensity_conversion" not in preset


def test_dtype_change_mid_sequence_keeps_results(tmp_path, make_loader):
    folder = tmp_path / "mixed-input"
    frames = _frames(count=6)
    frames[3] = frames[3].astype(np.uint16)
    write_tiff_folder(folder, frames)
    thread, events = _run(make_loader(folder))
    _assert_complete(thread, events, count=2)
    assert thread.input_plan.mode == "native"
    assert thread.execution_meta["partial_results_published"] is True
    stop = {"frame_index": 3, "expected_dtype": "float32", "found_dtype": "uint16"}
    assert thread.execution_meta["frame_count_warning"] == analysis_dtype_stop_warning(stop, 2)


def test_dtype_change_right_after_reference_reports_count_error(tmp_path, make_loader):
    folder = tmp_path / "mixed-input"
    frames = _frames(count=5)
    frames[1] = frames[1].astype(np.uint16)
    write_tiff_folder(folder, frames)
    thread, events = _run(make_loader(folder))
    assert thread.results == []
    assert events["errors"] == [tr("解析画像の数が予定と一致しないため、結果を確定できません。")]


def test_mixed_dtypes_at_start_use_legacy_uint8(tmp_path, make_loader):
    folder = tmp_path / "mixed-input"
    frames = _frames(count=5)
    frames[2] = frames[2].astype(np.uint16)
    write_tiff_folder(folder, frames)
    thread, events = _run(make_loader(folder))
    _assert_complete(thread, events, count=4)
    assert thread.input_plan.mode == "legacy_uint8"
    assert thread.input_plan.reason_codes == ("mixed_source_dtypes",)


def test_reference_range_with_other_dtype_reports_error(tmp_path, make_loader):
    folder = tmp_path / "mixed-reference"
    frames = _frames(count=6)
    frames[1] = frames[1].astype(np.uint16)
    write_tiff_folder(folder, frames)
    config = ReferenceFrameConfig(enabled=True, n_frames=2, start_offset=0)
    thread, events = _run(make_loader(folder), config=config)
    assert thread.input_plan.mode == "native"
    assert thread.results == []
    assert events["errors"] == [reference_dtype_error_message(
        AnalysisFrameDtypeError(1, "float32", "uint16"),
    )]


def test_nonfinite_first_frame_notice_and_total(tmp_path, make_loader):
    folder = tmp_path / "nonfinite-input"
    frames = _frames()
    frames[0][0, :2] = np.nan
    frames[2][0, 0] = np.inf
    write_tiff_folder(folder, frames)
    thread, events = _run(make_loader(folder))
    _assert_complete(thread, events)
    assert events["notices"] == [nonfinite_first_frame_notice(2)]
    preset = {}
    offset, scale, stage = thread.engine_intensity_record
    record_input_intensity_conversion(
        preset, thread._loader, plan=thread.input_plan,
        engine_offset=offset, engine_scale=scale, engine_stage=stage,
    )
    assert preset["input_intensity_conversion"]["nonfinite_replaced_pixels"] == {
        "nan": 2, "positive_infinity": 1, "negative_infinity": 0, "frames": 2,
    }


def test_bright_outliers_are_reported_and_recorded(tmp_path, make_loader):
    folder = tmp_path / "bright-input"
    frames = _frames()
    height = 30 * float(frames[0].std())
    for x, y in ((60, 40), (70, 50), (80, 60)):
        frames[0][y, x] += height
    write_tiff_folder(folder, frames)
    thread, events = _run(make_loader(folder))
    _assert_complete(thread, events)
    scan = thread.bright_outlier_scan
    assert scan["max_count"] == 3
    assert scan["max_count_index"] == 0
    assert events["notices"].count(bright_outlier_notice(scan)) == 1
    np.testing.assert_array_equal(thread.reference_frame, frames[0])
    preset = {}
    offset, scale, stage = thread.engine_intensity_record
    record_input_intensity_conversion(
        preset, thread._loader, plan=thread.input_plan,
        engine_offset=offset, engine_scale=scale, engine_stage=stage, bright_outlier_scan=scan,
    )
    assert preset["input_intensity_conversion"]["bright_outlier_scan"]["max_count"] == 3


@pytest.mark.parametrize("dtype,ghost", [("uint8", False), ("float32", True)])
def test_bright_outliers_not_scanned_for_uint8_or_legacy(
    tmp_path, make_loader, monkeypatch, dtype, ghost,
):
    calls = []

    def unexpected_scan(*args):
        calls.append(args)
        raise AssertionError("This input must not be scanned")

    monkeypatch.setattr("src.gui.app_window.scan_bright_outliers", unexpected_scan)
    folder = tmp_path / "input"
    write_tiff_folder(folder, _frames(dtype))
    thread, events = _run(make_loader(folder), _params(preprocess_static_layer=ghost))
    _assert_complete(thread, events)
    assert calls == []
    assert thread.bright_outlier_scan is None


def test_bright_scan_does_not_double_count_nonfinite_pixels(tmp_path, make_loader, monkeypatch):
    from src.core.analysis_input import scan_bright_outliers

    folder = tmp_path / "nonfinite-sampled-input"
    frames = _frames()
    frames[0][0, 0] = np.nan
    frames[1][0, 0] = np.inf
    frames[3][0, 0] = -np.inf
    write_tiff_folder(folder, frames)
    counts_after_scan = []

    def capture_scan(loader, roi, mode):
        result = scan_bright_outliers(loader, roi, mode)
        counts_after_scan.append(loader.nonfinite_pixel_counts())
        return result

    monkeypatch.setattr("src.gui.app_window.scan_bright_outliers", capture_scan)
    loader = make_loader(folder)
    thread, events = _run(loader)
    _assert_complete(thread, events)
    expected = {"nan": 1, "positive_infinity": 1, "negative_infinity": 1, "frames": 3}
    assert counts_after_scan == [expected]
    assert loader.nonfinite_pixel_counts() == expected
    assert [frame["index"] for frame in thread.bright_outlier_scan["frames"]] == [0, 1, 3]


def test_bright_scan_failure_keeps_native_analysis_running(tmp_path, make_loader, monkeypatch, caplog):
    def broken_scan(*args):
        raise RuntimeError("injected scan failure")

    monkeypatch.setattr("src.gui.app_window.scan_bright_outliers", broken_scan)
    folder = tmp_path / "input"
    frames = _frames()
    write_tiff_folder(folder, frames)
    thread, events = _run(make_loader(folder))
    _assert_complete(thread, events)
    assert thread.bright_outlier_scan is None
    np.testing.assert_array_equal(thread.reference_frame, frames[0])
    assert "injected scan failure" in caplog.text


def _gpu_params(mode):
    params = _params(subset_size=17, search_range=50)
    params.extra["gpu_execution"] = {
        "schema_version": 1, "mode": mode, "numerical_mode": "fast",
        "fused_threads": 512,
    }
    return params


def test_native_high_bit_reaches_the_workload_check(tmp_path, make_loader, monkeypatch):
    import sys
    from pathlib import Path
    from src.core import gpu_execution as ge
    monkeypatch.setattr(ge, "_runtime_candidates", lambda project_root: [Path(sys.executable)])
    folder = tmp_path / "float-input"
    write_tiff_folder(folder, _frames(width=200, height=160))
    thread, events = _run(make_loader(folder), _gpu_params("auto"))
    _assert_complete(thread, events)
    assert thread.execution_meta["actual_backend"] == "cpu"
    assert thread.execution_meta["reason_code"] == "auto_small_workload"
    assert thread.execution_meta["plan_reason_key"] == "small_workload"
    assert thread.execution_meta["plan_reason"] == ge.gpu_reason_text("small_workload", {})
    assert len(thread.results) == 3


def test_native_high_bit_required_reaches_the_runtime_check(tmp_path, make_loader, monkeypatch):
    from src.core import gpu_execution as ge
    calls = []
    def probe(*args, **kwargs):
        calls.append(1)
        return ge.GPUPreflightStatus(False, ge.gpu_reason_body("gpu_runtime_missing", {}), reason_key="gpu_runtime_missing")
    monkeypatch.setattr(ge, "probe_gpu_runtime", probe)
    folder = tmp_path / "float-input"
    write_tiff_folder(folder, _frames(width=200, height=160))
    thread, events = _run(make_loader(folder), _gpu_params("required"))
    expected = tr("{reason} GPU必須のため解析を開始しません。").format(reason=tr("このPCにはGPU用の実行環境がありません。"))
    assert calls == [1]
    assert events["errors"] == [expected]
    assert thread.results == []


def _set_gui_params(window):
    window._spin_subset.setValue(15)
    window._spin_step.setValue(8)
    window._spin_search.setValue(6)


def test_prestart_notice_shown_once(main_window, tmp_path, monkeypatch):
    float_folder, uint8_folder = tmp_path / "float-input", tmp_path / "uint8-input"
    write_tiff_folder(float_folder, _frames())
    write_tiff_folder(uint8_folder, _frames("uint8"))
    messages, starts = [], []
    monkeypatch.setattr(QMessageBox, "information", lambda _parent, title, text: messages.append((title, text)))
    monkeypatch.setattr(main_window, "_start_dic_analysis", lambda: starts.append(True))
    main_window._ui_profile_actions[UiProfile.RESEARCH].trigger()
    assert main_window._load_media_path(float_folder) is not None
    _set_gui_params(main_window)
    main_window._chk_ghost.setChecked(True)
    messages.clear()
    expected = analysis_input_notice(plan_analysis_input_for_loader(
        main_window._loader, main_window._current_ref_config(),
        main_window._build_current_params(),
    ))
    assert expected
    main_window._toggle_analysis()
    assert messages == [(tr("解析入力"), expected)]
    assert starts == [True]
    main_window._chk_ghost.setChecked(False)
    messages.clear()
    main_window._toggle_analysis()
    assert messages == [] and len(starts) == 2
    assert main_window._load_media_path(uint8_folder) is not None
    main_window._chk_ghost.setChecked(True)
    messages.clear()
    main_window._toggle_analysis()
    assert messages == [] and len(starts) == 3


def _complete_gui_run(window, folder, monkeypatch):
    messages = []
    for method in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, method,
                            lambda _parent, title, text: messages.append((title, text)))
    assert window._load_media_path(folder) is not None
    _set_gui_params(window)
    params = _params()
    thread, events = _run(window._loader, params)
    _assert_complete(thread, events)
    monkeypatch.setattr(window, "_thread", thread)
    monkeypatch.setattr(window, "_analysis_params", params)
    monkeypatch.setattr(window, "_analysis_preset_snapshot", window._preset_dict())
    window._on_analysis_done(True)
    assert (tr("完了"), tr("DIC 解析が完了しました。")) in messages
    return thread


def test_completion_status_shows_input_kind(main_window, tmp_path, monkeypatch):
    folder = tmp_path / "float-input"
    write_tiff_folder(folder, _frames())
    _complete_gui_run(main_window, folder, monkeypatch)
    assert tr("元の値") in main_window.statusBar().currentMessage()
    assert main_window._analysis_reference_frame.dtype == np.float32
    assert main_window._analysis_reference_display_frame.dtype == np.uint8
    assert "intensity_mode" not in json.dumps(main_window._project_preset_dict())
    record = main_window._analysis_preset_snapshot["input_intensity_conversion"]
    scale = record["engine_intensity_scale"]
    assert scale > 0 and scale != 1.0 and np.log2(scale).is_integer()
    scan = record["bright_outlier_scan"]
    assert set(scan) == {"frames", "max_count", "max_count_index", "max_count_threshold"}
    assert [frame["index"] for frame in scan["frames"]] == [0, 1, 3]


def test_project_roundtrip_keeps_both_references(main_window, tmp_path, monkeypatch):
    folder = tmp_path / "float-input"
    frames = _frames()
    write_tiff_folder(folder, frames)
    _complete_gui_run(main_window, folder, monkeypatch)
    path = tmp_path / "native.dicproj"
    ProjectFile.save(
        str(path), preset=main_window._project_preset_dict(),
        results=main_window._results, source_path=str(folder), source_mode="folder",
        reference_frame=main_window._analysis_reference_display_frame,
        analysis_reference_frame=main_window._analysis_reference_frame,
    )
    data = ProjectFile.load(str(path))
    assert data.reference_frame.dtype == np.uint8
    assert data.analysis_reference_frame.dtype == np.float32
    assert np.array_equal(data.analysis_reference_frame, frames[0])


def test_mudic_runs_on_native_values(tmp_path, make_loader):
    pytest.importorskip("muDIC")
    blobs = make_blobs(np.random.default_rng(20261011), 320, 240, margin=45)
    base = render_translation(blobs, 320, 240, 0.0, 0.0)
    mean, std = float(base.mean()), float(base.std())
    shifts = [(0.31, 0.12), (0.74, -0.28)]
    source = [base, *(render_translation(blobs, 320, 240, dx, dy) for dx, dy in shifts)]
    frames = [np.float32(2.889 + 0.047 * ((frame - mean) / std)) for frame in source]
    folder = tmp_path / "mudic-input"
    write_tiff_folder(folder, frames)
    params = DICParameters(method="muDIC", n_elements_x=6, n_elements_y=5, b_spline_order=3)
    thread, events = _run(make_loader(folder), params, roi=(20, 20, 280, 200))
    _assert_complete(thread, events, count=2)
    assert thread.input_plan.mode == "native"
    assert thread.input_plan.reason_codes == ()
    assert np.array_equal(thread.reference_frame, frames[0])
    assert thread.engine_intensity_record == (0.0, 1.0, "none")
    errors = [float(np.sqrt(np.nanmean((result.u - dx) ** 2 + (result.v - dy) ** 2)))
              for result, (dx, dy) in zip(thread.results, shifts)]
    assert all(error <= 0.001 for error in errors), errors


def test_worker_count_and_preparation_status_fit_window(main_window, app, tmp_path):
    from src.core.parallel_batch import worker_reduction_message

    main_window.resize(820, 620)
    main_window.show()
    app.processEvents()
    main_window._busy.show_busy(tr("DIC 解析中…"), percent=0, sub="", cancellable=True)
    info = {"requested_workers": 21, "planned_workers": 7, "reduction_reason": "memory"}
    before = main_window.statusBar().currentMessage()
    main_window._on_cpu_parallel_planned(info)
    text = tr("計算用のプロセスを起動中（{i}/{n}）").format(i=3, n=7)
    main_window._on_analysis_status(text)
    app.processEvents()
    # The title keeps the worker count; the reason for the reduction is not
    # shown, and the line below tells what is being prepared.
    title = tr("DIC 解析中…（並列 {workers}）").format(workers=7)
    assert main_window.size().width() == 820
    assert main_window.size().height() == 620
    assert main_window.statusBar().currentMessage() == before
    assert worker_reduction_message(info).split("\n")[0] not in (
        main_window.statusBar().currentMessage())
    assert main_window._busy._label.text() == title
    assert main_window._busy._sub_label.text() == text
    assert main_window.grab().save(str(tmp_path / "worker_reduction_notice_820x620.png"))
    geometry = []
    widget = main_window._busy
    while widget is not None:
        geometry.append({"class": type(widget).__name__, "name": widget.objectName(),
                         "width": widget.width(), "height": widget.height()})
        widget = widget.parentWidget()
    (tmp_path / "worker_reduction_geometry.json").write_text(
        json.dumps(geometry, indent=2), encoding="utf-8")
    assert main_window._busy._sub_label.sizeHint().width() <= main_window._busy._sub_label.width()
    assert main_window._busy._label.sizeHint().width() <= main_window._busy._label.width()
    _assert_busy_card_fits(main_window)
    main_window._on_frame_count(10, 100)
    assert main_window._busy._label.text() == title
    main_window._busy.hide_busy()


def test_busy_overlay_resize_and_cancel_reach_analysis(main_window, app, monkeypatch):
    from types import SimpleNamespace

    window = main_window
    window.resize(820, 620)
    window.show()
    busy = window._busy
    busy.show_busy(tr("DIC 解析中…"), cancellable=True)
    app.processEvents()
    parent = busy.parentWidget()
    assert parent is window._viewport
    assert busy.geometry() == parent.rect()
    original = busy.size()
    window.resize(1000, 700)
    app.processEvents()
    assert busy.geometry() == parent.rect()
    assert busy.width() > original.width()
    assert busy.height() > original.height()
    stopped = []
    with monkeypatch.context() as patcher:
        patcher.setattr(window, "_thread", SimpleNamespace(
            isRunning=lambda: True, stop=lambda: stopped.append(True)))
        busy._btn_cancel.click()
        assert stopped == [True]
        assert window._cancel_requested
        assert window._btn_run.text() == tr("停止中…")
    busy.hide_busy()


@pytest.mark.parametrize("message", [
    "プロジェクト保存中…", "プロジェクト読込中…", "有限ひずみキャッシュ計算後に保存…",
])
def test_busy_overlay_io_reuse_keeps_progress_visible(main_window, app, message):
    window = main_window
    window.resize(820, 620)
    window.show()
    window._begin_io_busy(tr(message), "example.dicproj")
    app.processEvents()
    busy = window._busy
    assert busy.is_active() and busy.isVisible()
    assert busy.geometry() == busy.parentWidget().rect()
    assert busy._label.text() == tr(message)
    assert busy._sub_label.text() == "example.dicproj"
    assert busy._label.sizeHint().width() <= busy._label.width()
    assert not busy._btn_cancel.isVisible()
    window._end_io_busy()
    assert not busy.is_active() and not busy.isVisible()


@pytest.fixture(params=["ja", "en"])
def window_in_language(request, app):
    from src import i18n
    from src.gui.app_window import MainWindow

    previous = i18n.get_language()
    i18n.set_language(request.param)
    window = MainWindow()
    try:
        yield window
    finally:
        window._shell_force_close = True
        with pytest.MonkeyPatch.context() as patcher:
            patcher.setattr(QMessageBox, "information", lambda *_a, **_k: None)
            assert window.close(), "main window rejected teardown"
        app.processEvents()
        i18n.set_language(previous)


def _assert_busy_card_fits(window):
    """The progress card, and every wrapped line of its text, lies inside the image view."""
    from PySide6.QtWidgets import QFrame

    busy = window._busy
    card = busy.findChild(QFrame, "BusyOverlayCard")
    assert busy.parentWidget() is window._viewport
    assert busy.geometry() == window._viewport.rect()
    assert busy.rect().contains(card.geometry())
    for widget in (busy._label, busy._sub_label, busy._bar, busy._btn_cancel):
        if widget.isVisible():
            assert card.rect().contains(widget.geometry())
    for label in (busy._label, busy._sub_label):
        assert label.height() >= label.heightForWidth(label.width())


def _press_receivers(app, window, target, point=None):
    """Press through the window system path (QWindow) and list the widgets that saw it."""
    from PySide6.QtCore import QEvent, QObject, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QFrame

    busy = window._busy
    watched = [busy, busy.findChild(QFrame, "BusyOverlayCard"), busy._btn_cancel, target]
    hits = []

    class _Recorder(QObject):
        def eventFilter(self, obj, event):
            if event.type() == QEvent.Type.MouseButtonPress:
                hits.append(obj)
            return False

    recorder = _Recorder()
    for widget in watched:
        widget.installEventFilter(recorder)
    try:
        local = point if point is not None else target.rect().center()
        QTest.mouseClick(window.windowHandle(), Qt.LeftButton, Qt.NoModifier,
                         target.mapTo(window, local))
        app.processEvents()
    finally:
        for widget in watched:
            widget.removeEventFilter(recorder)
    return hits


def _click_another_sidebar_tab(app, window):
    tabs = window._tabs_panel
    bar = tabs.tabBar()
    index = next(
        i for i in range(bar.count())
        if i != tabs.currentIndex() and bar.isTabEnabled(i) and bar.isTabVisible(i)
        and bar.rect().contains(bar.tabRect(i).center()))
    hits = _press_receivers(app, window, bar, bar.tabRect(index).center())
    assert hits == [bar]
    assert tabs.currentIndex() == index


def test_worker_count_and_preparation_status_fit_view_in_both_languages(
        window_in_language, app, tmp_path):
    window = window_in_language
    window.resize(820, 620)
    window.show()
    app.processEvents()
    window._busy.show_busy(tr("DIC 解析中…"), percent=0, sub="", cancellable=True)
    info = {"requested_workers": 21, "planned_workers": 7, "reduction_reason": "memory"}
    window._on_cpu_parallel_planned(info)
    text = tr("計算用のプロセスを起動中（{i}/{n}）").format(i=7, n=7)
    window._on_analysis_status(text)
    app.processEvents()
    assert window._busy._sub_label.text() == text
    assert window._busy._label.text() == tr(
        "DIC 解析中…（並列 {workers}）").format(workers=7)
    assert window._viewport.width() < 300
    _assert_busy_card_fits(window)
    assert window.grab().save(str(tmp_path / "worker_reduction_notice_view_820x620.png"))
    window.resize(1280, 800)
    app.processEvents()
    _assert_busy_card_fits(window)
    window._busy.hide_busy()


@pytest.mark.parametrize("kind", ["progress", "io"])
def test_busy_overlay_leaves_sidebar_and_display_controls_usable(window_in_language, app, kind):
    window = window_in_language
    window.resize(820, 620)
    window.show()
    app.processEvents()
    busy = window._busy
    if kind == "progress":
        busy.show_busy(tr("画像処理中…"), percent=0, cancellable=True)
    else:
        window._begin_io_busy(tr("プロジェクト保存中…"), "example.dicproj")
    app.processEvents()
    assert busy.isVisible()
    _assert_busy_card_fits(window)
    # The view itself stays covered by the progress display.
    view_point = window._viewport.mapTo(window, window._viewport.rect().center())
    hit = window.childAt(view_point)
    assert hit is busy or busy.isAncestorOf(hit)
    _click_another_sidebar_tab(app, window)
    combo = window._combo_display_mode
    hits = _press_receivers(app, window, combo)
    combo.hidePopup()
    assert hits == [combo]
    if kind == "progress":
        busy.hide_busy()
    else:
        window._end_io_busy()
    assert not busy.isVisible()


def test_dic_analysis_locks_settings_but_not_the_sidebar(
    window_in_language, app, tmp_path, monkeypatch,
):
    import src.gui.app_window as window_module

    window = window_in_language
    folder = tmp_path / "float-input"
    write_tiff_folder(folder, _frames())
    for method in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, method, lambda *_a, **_k: None)
    window.resize(820, 620)
    window.show()
    app.processEvents()
    assert window._load_media_path(folder) is not None
    _set_gui_params(window)

    class _Signal:
        def connect(self, _slot):
            pass

    started, stopped = [], []

    class _Worker:
        def __init__(self, *_args, **_kwargs):
            for name in ("progress", "frame_count", "frame_ready", "status",
                         "input_notice", "cpu_parallel_planned",
                         "analysis_done", "error", "finished"):
                setattr(self, name, _Signal())

        def start(self):
            started.append(True)

        def isRunning(self):
            return True

        def stop(self):
            stopped.append(True)

    monkeypatch.setattr(window_module, "AnalysisThread", _Worker)
    try:
        window._start_dic_analysis()
        app.processEvents()
        assert started == [True]
        busy = window._busy
        assert busy.isVisible()
        _assert_busy_card_fits(window)
        for widget in (window._combo_method, window._spin_subset, window._spin_step,
                       window._spin_search, window._combo_subpixel,
                       window._btn_load_folder, window._btn_load_video,
                       window._popt_btn_run):
            assert not widget.isEnabled()
        assert window._btn_run.isEnabled()
        assert window._btn_run.text() == tr("解析停止")
        _click_another_sidebar_tab(app, window)
        assert stopped == [] and not window._cancel_requested
        assert isinstance(window._thread, _Worker)
    finally:
        window._thread = None
        window._analysis_in_progress = False
        window._set_param_widgets_enabled(True)
        window._busy.hide_busy()





def test_optimizer_base_params_have_no_native_key(main_window, monkeypatch):
    params = _params()
    params.extra["intensity_mode"] = "native"
    monkeypatch.setattr(main_window, "_build_current_params", lambda **_kwargs: params)
    result = main_window._build_optimizer_base_params()
    assert "intensity_mode" not in result.extra




def _capture_thread_engine_stage(thread):
    preset = {}
    offset, scale, stage = thread.engine_intensity_record
    record_input_intensity_conversion(
        preset, thread._loader, plan=thread.input_plan,
        engine_offset=offset, engine_scale=scale, engine_stage=stage,
        bright_outlier_scan=thread.bright_outlier_scan,
    )
    return preset["input_intensity_conversion"]


def test_engine_stage_recorded_for_uint8(tmp_path, make_loader):
    from tests.native_input_support import dense_pattern_pair, to_uint8

    reference, targets = dense_pattern_pair(
        20261008, 420, 340, [(0.25, 0.37), (0.65, -0.21)])
    folder = tmp_path / "uint8-stage"
    write_tiff_folder(folder, [to_uint8(image, 128, 15) for image in [reference, *targets]])
    thread, events = _run(
        make_loader(folder),
        DICParameters(subset_size=21, step_size=10, search_range=10),
        roi=(10, 10, 400, 320),
    )
    _assert_complete(thread, events, count=2)
    assert thread.engine_intensity_record == (128.0, 4.0, "after_preprocess")
    record = _capture_thread_engine_stage(thread)
    assert record["engine_intensity_stage"] == "after_preprocess"
    assert record["engine_intensity_offset"] == 128.0
    assert record["engine_intensity_scale"] == 4.0
    assert record["analysis_input_mode"] == "native"
    assert record["source_dtype"] == "uint8"
    assert "intensity_mode" not in thread._params.extra


def test_engine_stage_recorded_for_native(tmp_path, make_loader):
    from src.core.dic_engine import reference_intensity_normalization

    folder = tmp_path / "native-stage"
    frames = _frames()
    write_tiff_folder(folder, frames)
    thread, events = _run(make_loader(folder))
    _assert_complete(thread, events)
    assert thread.engine_intensity_record[2] == "before_preprocess"
    record = _capture_thread_engine_stage(thread)
    norm = reference_intensity_normalization(frames[0], None)
    assert record["engine_intensity_stage"] == "before_preprocess"
    assert record["engine_intensity_offset"] == norm["offset"]
    assert record["engine_intensity_scale"] == 2.0 ** norm["scale_log2"]


def test_retired_lucas_kanade_emits_error_without_uint8_results(tmp_path, make_loader):
    folder = tmp_path / "lucas-kanade-stage"
    write_png_folder(folder, _frames("uint8"))
    thread, events = _run(make_loader(folder), _params(method="OpticalFlow"))
    assert len(events["errors"]) == 1
    assert "Lucas-Kanade" in events["errors"][0]
    assert not thread.results
    assert all(result is None for result in events["frame_results"])
    assert True not in events["done"]
    assert thread._params.method == "OpticalFlow"

def _optimizer_notice_frames(dtype="float32"):
    reference, targets = speckle_series(
        20261008, 160, 120, [(0.2 * k, 0.1 * k) for k in range(1, 5)])
    patterns = [reference, *targets]
    if dtype == "uint16":
        return [np.clip(np.rint(2000 + 638 * b), 0, 65535).astype(np.uint16)
                for b in patterns]
    if dtype == "uint8":
        return [np.clip(np.rint(110 + 40 * b), 0, 255).astype(np.uint8)
                for b in patterns]
    return [np.float32(2.889 + 0.047 * b) for b in patterns]


def test_optimizer_native_input_shows_no_notice(main_window, tmp_path, caplog):
    import logging

    for dtype, mode in (("float32", "native"), ("uint8", "legacy_uint8")):
        folder = tmp_path / f"optimizer-{dtype}"
        write_tiff_folder(folder, _optimizer_notice_frames(dtype))
        main_window._loader = ImageLoader(str(folder))
        ranged = None
        try:
            ranged = main_window._loader.with_range(start=0, end=5, step=1)
            main_window.statusBar().clearMessage()
            caplog.set_level(logging.INFO, logger="src.gui.app_window")
            main_window._report_optimizer_input(ranged)
            assert main_window.statusBar().currentMessage() == ""
            expected = f"optimizer input: {mode} (source dtype {dtype})"
            assert any(record.getMessage() == expected for record in caplog.records)
        finally:
            if ranged is not None:
                ranged.close()
            main_window._loader.close()
            main_window._loader = None


def test_optimizer_notice_for_mixed_dtypes(main_window, tmp_path, caplog):
    import logging
    from src.core.optimizer_input import optimizer_input_is_native

    frames = _optimizer_notice_frames()
    frames[2] = _optimizer_notice_frames("uint16")[2]
    folder = tmp_path / "optimizer-mixed"
    write_tiff_folder(folder, frames)
    main_window._loader = ImageLoader(str(folder))
    ranged = None
    try:
        ranged = main_window._loader.with_range(start=0, end=5, step=1)
        main_window.statusBar().clearMessage()
        caplog.set_level(logging.INFO, logger="src.gui.app_window")
        main_window._report_optimizer_input(ranged)
        assert main_window.statusBar().currentMessage() == tr(
            "画像の型が混ざっているため、最適化は8 bitに変換した画像で比較します。")
        assert any(record.getMessage() ==
                   "optimizer input: legacy_uint8 (source dtype float32)"
                   for record in caplog.records)
        assert optimizer_input_is_native(ranged) is False
    finally:
        if ranged is not None:
            ranged.close()
        main_window._loader.close()
        main_window._loader = None


def test_optimizer_worker_names_the_image_of_another_dtype(monkeypatch):
    from types import SimpleNamespace
    from src.core import optimizer_stage12
    from src.gui.app_window import _PracticalOptWorker, optimizer_dtype_error_message

    class Loader:
        def __init__(self):
            self.closed = 0

        def close(self):
            self.closed += 1

    dtype_error = AnalysisFrameDtypeError(3, "float32", "uint16")
    for error in (dtype_error, ValueError("x")):
        class Optimizer:
            def __init__(self, *args, **kwargs):
                pass

            def run(self):
                raise error

        with monkeypatch.context() as patcher:
            patcher.setattr(optimizer_stage12, "Stage12Optimizer", Optimizer)
            loader = Loader()
            worker = _PracticalOptWorker(
                loader, None, SimpleNamespace(
                    uniform_n_frames=5, subset_min=11, subset_max=15, subset_step=2),
                base_params=DICParameters(n_workers=1))
            errors, done = [], []
            worker.error.connect(errors.append)
            worker.done.connect(lambda: done.append(True))
            worker.run()
        assert len(errors) == 1
        if error is dtype_error:
            assert errors[0] == optimizer_dtype_error_message(error)
            assert errors[0] == tr(
                "画像の型が途中で変わるため、最適化を完了できませんでした（{index} 枚目が {current}、先頭は {first}）。\n同じ型の画像だけにしてから、もう一度実行してください。"
            ).format(index=4, current="uint16", first="float32")
            assert errors[0] != reference_dtype_error_message(error)
        else:
            assert errors[0] == tr(
                "解析を完了できませんでした。\n対象データと解析設定を確認してから再実行してください。")
        assert done == []
        assert loader.closed == 1


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("reference_kind", ["first", "average", "separate"])
def test_roi_unused_range_overflow_matches_clean_analysis(
        tmp_path, make_loader, dtype, reference_kind):
    clean = [a.astype(dtype) for a in _frames(count=4)]
    changed = [a.copy() for a in clean]
    if dtype == "float64":
        for a in changed:
            a[2, 2] = 1e300
    else:
        changed[2][2, 2] = np.float32(3e38)
    before = [a.tobytes() for a in changed]
    outputs = []
    for name, images in (("clean", clean), ("outside", changed)):
        folder = tmp_path / name
        write_tiff_folder(folder, images)
        loader = make_loader(folder)
        config = None
        if reference_kind == "average":
            config = ReferenceFrameConfig(enabled=True, n_frames=2)
        elif reference_kind == "separate":
            ref_folder = tmp_path / (name + "_reference")
            write_tiff_folder(ref_folder, [images[0]])
            config = ReferenceFrameConfig(enabled=True, use_range=True,
                                          source_path=str(ref_folder), ref_start=0, ref_end=1)
        thread, events = _run(loader, _params(subset_size=11, search_range=4),
                              roi=(16, 16, 72, 48), config=config)
        _assert_complete(thread, events, count=3 if reference_kind == "first" else 4)
        assert loader.analysis_intensity_region is None
        assert loader.nonfinite_pixel_counts() == {
            "nan": 0, "positive_infinity": 0, "negative_infinity": 0, "frames": 0,
        }
        outputs.append(thread.results)
    for original, actual in zip(*outputs, strict=True):
        for field in ("displacements", "correlation", "exx", "eyy", "exy"):
            assert getattr(original, field).tobytes() == getattr(actual, field).tobytes(), field
    assert before == [a.tobytes() for a in changed]


@pytest.mark.parametrize("location", [(20, 20), (8, 8)])
def test_roi_range_overflow_in_roi_or_required_margin_stops_and_restores_loader(
        tmp_path, make_loader, location):
    images = [a.astype(np.float64) for a in _frames(count=3)]
    images[-1][location] = 1e300
    folder = tmp_path / "inside"
    write_tiff_folder(folder, images)
    loader = make_loader(folder)
    previous = (0, 0, 1, 1)
    loader.set_analysis_intensity_region(previous)
    thread, events = _run(loader, _params(subset_size=11, search_range=4),
                          roi=(16, 16, 72, 48))
    assert len(events["errors"]) == 1
    assert "float32" in events["errors"][0]
    assert not thread.results
    assert True not in events["done"]
    assert loader.analysis_intensity_region == previous


@pytest.mark.parametrize("override", [
    {"global_motion_comp": True}, {"update_reference": True, "subpixel_method": "icgn"},
    {"adaptive_reference": True}, {"subpixel_method": "icgn"},
    {"preprocess_blur_sigma": 1.0},
    {"preprocess_static_layer": True},
])
def test_roi_global_or_moving_analysis_rejects_outside_range_overflow(override):
    from src.core.input_errors import ImagingUserError
    image = _frames(count=1)[0].astype(np.float64)
    image[2, 2] = 1e300
    params = _params(**override)
    params.extra["intensity_mode"] = "native"
    if params.preprocess_static_layer:
        # Ghost removal rejects native input before processing an image.
        with pytest.raises(ValueError, match="まだ対応していません"):
            DICEngine(params)
        return
    engine = DICEngine(params)
    try:
        with pytest.raises(ImagingUserError, match="float32"):
            engine.set_reference_image(image, (16, 16, 72, 48))
    finally:
        engine.close()


def test_native_process_analysis_matches_direct_bytes(tmp_path, make_loader, monkeypatch):
    """Run actual child processes; only memory and worker planning are fixed."""
    from src.core import hardware, parallel_batch

    monkeypatch.setattr(hardware, "available_memory_bytes", lambda: 8 * 1024 ** 3)
    monkeypatch.setattr(parallel_batch, "_auto_procs", lambda: 4)
    pools, child_pids = [], set()
    original_pool = parallel_batch.ProcessPoolExecutor

    class ObservedPool(original_pool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            pools.append(self)

        def __exit__(self, *args):
            child_pids.update(self._processes or {})
            return super().__exit__(*args)

    monkeypatch.setattr(parallel_batch, "ProcessPoolExecutor", ObservedPool)
    reference, targets = speckle_series(
        20261008, 128, 96, [(0.02 * k, 0.01 * k) for k in range(1, 101)],
    )
    folder = tmp_path / "native-process-101"
    write_tiff_folder(folder, [np.float32(3.0 + 0.1 * b)
                              for b in [reference, *targets]])
    thread, events = _run(make_loader(folder), _params())
    _assert_complete(thread, events, count=100)
    plan = thread.execution_meta["cpu_parallel"]
    assert plan["mode"] == "process"
    assert plan["planned_workers"] >= 2
    assert plan["fallback_to_sequential"] is False
    assert pools and len(child_pids) >= 2 and os.getpid() not in child_pids
    assert thread.input_plan.mode == "native"
    assert thread._params.extra["intensity_mode"] == "native"

    direct = DICEngine(_params(extra={"intensity_mode": "native"}))
    try:
        frames = make_loader(folder).analysis_frames(mode="native")
        direct.set_reference_image(next(frames), None)
        for actual, frame in zip(thread.results, frames):
            expected = direct.process_frame(frame)
            for field in ("displacements", "correlation", "exx", "eyy", "exy"):
                a, b = np.asarray(getattr(actual, field)), np.asarray(getattr(expected, field))
                assert a.shape == b.shape and a.dtype == b.dtype
                assert a.tobytes() == b.tobytes(), field
    finally:
        direct.close()
