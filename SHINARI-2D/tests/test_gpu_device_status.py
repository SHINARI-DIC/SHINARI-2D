"""Single-analysis device reason display; GPU execution is never required."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from src import i18n
from src.core import gpu_execution as ge
from src.core.dic_engine import DICParameters, DICResult
from src.core.io_handler import ImageLoader
from src.gui import app_window as aw
from tests.native_input_support import write_png_folder
from tests.test_analysis_thread_input_mode import _frames, _run, _assert_complete


@pytest.fixture
def status_window(request, monkeypatch):
    monkeypatch.setattr(i18n, "_LANG", "ja")
    w = request.getfixturevalue("main_window")
    i18n.set_language("ja")
    dialogs, messages = [], []
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, kind, lambda *args, _kind=kind, **kwargs: dialogs.append((_kind, args)))
    original = w.statusBar().showMessage
    def show_message(text, timeout=0):
        messages.append((text, timeout))
        original(text, timeout)
    monkeypatch.setattr(w.statusBar(), "showMessage", show_message)
    monkeypatch.setattr(aw, "record_input_intensity_conversion", lambda *args, **kwargs: None)
    monkeypatch.setattr(w, "_update_display", lambda: None)
    yield w, messages, dialogs
    # Remove the non-QThread stub before the real window's close checks.
    w._thread = None
    w._pending_finite_cache_after_analysis = False
    w._shell_force_close = True
    assert w.close()


def _complete(w, meta, *, completed=True):
    shape = (2, 2)
    result = DICResult(
        displacements=np.zeros((*shape, 2)), correlation=np.ones(shape),
        exx=np.zeros(shape), eyy=np.zeros(shape), exy=np.zeros(shape),
        grid_x=np.array([[10., 20.], [10., 20.]]),
        grid_y=np.array([[10., 10.], [20., 20.]]),
    )
    w._thread = SimpleNamespace(results=[result], execution_meta=deepcopy(meta), _loader=None)
    w._on_analysis_done(completed)


def test_stop_with_partial_results_reports_stop_in_status_bar(status_window):
    w, messages, _ = status_window
    _complete(w, _caution(), completed=False)
    assert w._results and messages[-1][0] == "解析を停止しました。"
    assert not any("解析完了" in text for text, _timeout in messages)


def _caution():
    return dict(actual_backend="cpu", cpu_fallback=False,
                plan_reason_key="qualification_missing",
                plan_reason=ge.gpu_reason_text("qualification_missing", {}))


def _fallback():
    return dict(actual_backend="cpu", cpu_fallback=True, discarded_gpu_frames=2,
                fallback_reason_key="low_texture_frame",
                fallback_reason=ge.gpu_reason_text("low_texture_frame", {"frame": 3}),
                plan_reason_key="")


def test_device_label_exists_and_starts_empty(status_window):
    w, _, _ = status_window
    assert w._lbl_status_device.text() == ""
    assert w._lbl_status_device.toolTip() == ""
    layout = w.statusBar().layout()
    def contains(layout):
        return any(layout.itemAt(i).widget() is w._lbl_status_device or
                   (layout.itemAt(i).layout() is not None and contains(layout.itemAt(i).layout()))
                   for i in range(layout.count()))
    assert contains(layout)


def test_gpu_completion(status_window):
    w, messages, _ = status_window
    _complete(w, dict(actual_backend="gpu", cpu_fallback=False, plan_reason_key=""))
    assert w._lbl_status_device.text() == "計算装置: GPU"
    assert w._lbl_status_device.toolTip() == ""
    assert "計算装置: GPU" in w.statusBar().currentMessage()
    assert messages[-1][1] == 5000


def test_cpu_with_information_reason(status_window):
    w, messages, _ = status_window
    _complete(w, dict(actual_backend="cpu", plan_reason_key="gpu_runtime_missing",
                      plan_reason=ge.gpu_reason_text("gpu_runtime_missing", {})))
    assert w._lbl_status_device.text() == "計算装置: CPU"
    assert w._lbl_status_device.toolTip() == ""
    assert "CPUで解析" not in w.statusBar().currentMessage()
    assert messages[-1][1] == 5000


def test_cpu_with_caution_reason(status_window):
    w, messages, _ = status_window
    meta = _caution()
    _complete(w, meta)
    assert w._lbl_status_device.text() == "計算装置: CPU（理由あり）"
    assert w._lbl_status_device.toolTip() == meta["plan_reason"]
    text = w.statusBar().currentMessage()
    assert text == "解析完了（計算装置: CPU、解析入力: 記録なし）。" + meta["plan_reason"].replace("\n", " ")
    assert "このPCはGPUの確認が済んでいません。" in text and "\n" not in text
    assert messages[-1][1] == 0


def test_cpu_after_fallback(status_window):
    w, messages, _ = status_window
    _complete(w, _fallback())
    assert w._lbl_status_device.text() == "計算装置: CPU（理由あり）"
    assert "3枚目" in w._lbl_status_device.toolTip()
    assert messages[-1][1] == 0


def test_completion_warning_has_priority(status_window):
    w, messages, _ = status_window
    _complete(w, dict(_fallback(), frame_count_warning="w"))
    assert "w" in w.statusBar().currentMessage()
    assert "3枚目" not in w.statusBar().currentMessage()
    assert w._lbl_status_device.text() == "計算装置: CPU（理由あり）"
    assert messages[-1][1] == 10000


def test_label_is_cleared(status_window, monkeypatch):
    w, _, _ = status_window
    _complete(w, _caution())
    w._refresh_file_label()
    assert w._lbl_status_device.text() == w._lbl_status_device.toolTip() == ""
    _complete(w, _caution())
    def invalid_parameters():
        raise ValueError("prevent thread construction")
    monkeypatch.setattr(w, "_build_current_params", invalid_parameters)
    w._start_dic_analysis()
    assert w._lbl_status_device.text() == w._lbl_status_device.toolTip() == ""


def test_thread_records_reason_keys(tmp_path, monkeypatch, app):
    monkeypatch.setattr(ge, "_runtime_candidates", lambda project_root: [Path(sys.executable)])
    folder = tmp_path / "uint8"
    write_png_folder(folder, _frames("uint8", width=200, height=160))
    loader = ImageLoader.from_folder(str(folder))
    try:
        params = DICParameters(subset_size=17, search_range=50, step_size=8, n_workers=1,
            extra={"gpu_execution": {"schema_version": 1, "mode": "auto", "numerical_mode": "fast", "fused_threads": 512}})
        thread, events = _run(loader, params)
        _assert_complete(thread, events)
        assert thread.execution_meta["plan_reason_key"] == "small_workload"
        assert thread.execution_meta["capability_key"] == "parabola"
        assert thread.execution_meta["fallback_reason_key"] == ""
    finally:
        loader.close()


@pytest.mark.parametrize("mode", ["cpu", "auto", "required"])
@pytest.mark.parametrize("language", ["ja", "en"])
def test_startup_wait_status_precedes_planning_and_timeout_starts_no_analysis(
    tmp_path, monkeypatch, app, mode, language,
):
    monkeypatch.setattr(i18n, "_LANG", language)
    folder = tmp_path / "startup-input"
    write_png_folder(folder, _frames("uint8", count=2))
    loader = ImageLoader.from_folder(str(folder))
    params = DICParameters(subset_size=17, search_range=12, step_size=8,
        extra={"gpu_execution": {"schema_version": 1, "mode": mode,
                                 "numerical_mode": "fast", "fused_threads": 512}})
    thread = aw.AnalysisThread(loader, params)
    statuses, errors, done, published = [], [], [], []
    thread.status.connect(statuses.append)
    thread.error.connect(errors.append)
    thread.analysis_done.connect(done.append)
    thread.frame_ready.connect(lambda _frame, result: published.append(result))
    waiting = i18n.tr("GPUの起動を確認中…（最大2分、停止できます）")
    timeout = ge.gpu_reason_body("gpu_probe_timeout", {})

    def timeout_plan(*_args, **kwargs):
        assert (waiting in statuses) is (mode != "cpu")
        assert kwargs["is_cancelled"]() is False
        raise ge.GPUExecutionError(timeout)

    monkeypatch.setattr(ge, "plan_gpu_execution", timeout_plan)
    try:
        thread.run()
        assert errors == [timeout]
        assert True not in done
        assert not thread.results
        assert all(result is None for result in published)
        if language == "en":
            assert "up to 2 minutes" in waiting
    finally:
        loader.close()


def test_project_roundtrip_keeps_reason_keys(status_window):
    w, _, _ = status_window
    _complete(w, _caution())
    restored = json.loads(json.dumps(w._project_preset_dict()))
    assert restored["gpu_execution_meta"]["plan_reason_key"] == "qualification_missing"


def test_window_fits_820_by_620(status_window):
    w, _, _ = status_window
    _complete(w, _caution())
    w.resize(820, 620)
    w.show()
    QApplication.processEvents()
    assert w.width() == 820
    assert w.minimumSizeHint().width() <= 820
