"""GUI regression checks for temporal integration in Lab Mode."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from src.core.dic_engine import DICResult
from src.gui import app_window as aw
from src.gui.app_window import MainWindow
from src.gui.ui_profile import UiProfile, UiProfilePolicy
from src.i18n import set_language, tr


def _result(displacement: float) -> DICResult:
    shape = (2, 2)
    zeros = np.zeros(shape, dtype=np.float32)
    gx, gy = np.meshgrid(
        np.arange(2, dtype=np.float32),
        np.arange(2, dtype=np.float32),
    )
    uv = np.zeros(shape + (2,), dtype=np.float32)
    uv[..., 0] = displacement
    return DICResult(
        displacements=uv,
        correlation=np.ones(shape, dtype=np.float32),
        exx=zeros.copy(),
        eyy=zeros.copy(),
        exy=zeros.copy(),
        grid_x=gx,
        grid_y=gy,
    )


def _enable_research(window: MainWindow) -> None:
    window._ui_profile_policy = UiProfilePolicy(UiProfile.RESEARCH)
    window._apply_ui_profile_visibility()


def _install_valid_temporal_cache(window: MainWindow):
    raw = [_result(float(index)) for index in range(25)]
    temporal = [_result(100.0 + index) for index in range(25)]
    window._thread = None
    window._results = raw
    window._results_generation += 1
    window._spin_fps.setValue(2000.0)
    preset = window._temporal_integration_panel.to_preset_value()
    preset["parameters"].update({
        "enabled": True, "window_frames": 21, "cutoff_hz": 200.0,
    })
    assert window._temporal_integration_panel.set_from_preset(preset)
    window._sync_temporal_integration_input_context()
    window._temporal_integration_cache = temporal
    window._temporal_integration_cache_key = (
        window._temporal_integration_cache_key_now()
    )
    return raw, temporal


def test_temporal_display_returns_to_raw_for_missing_or_stale_cache(app):
    set_language("ja")
    window = MainWindow()
    try:
        _enable_research(window)
        combo = window._combo_display_mode
        # Lab Mode alone does not offer a result that was never calculated.
        assert combo.findData("heatmap_temporal_p") == -1
        assert combo.findData("heatmap_raw") >= 0

        _raw, _temporal = _install_valid_temporal_cache(window)
        window._sync_profile_display_modes(refresh_views=False)
        temporal_index = combo.findData("heatmap_temporal_p")
        assert temporal_index >= 0

        # A choice whose result went stale behind the list still returns to raw.
        stale_key = window._temporal_integration_cache_key
        window._temporal_integration_cache_key = None
        combo.setCurrentIndex(temporal_index)
        assert combo.currentData() == "heatmap_raw"
        status = window._temporal_integration_panel.findChild(
            aw.QLabel, "temporalIntegrationStatus"
        )
        assert "生の結果へ戻しました" in status.text()
        window._temporal_integration_cache_key = stale_key

        combo.setCurrentIndex(combo.findData("heatmap_temporal_p"))
        assert combo.currentData() == "heatmap_temporal_p"
        assert "選択肢から外れ" in combo.toolTip()

        # A changed numerical setting makes the cache stale, removes the choice
        # and returns the canonical display selector to the independent-frame
        # result; the same setting offers it again.
        cutoff = window._temporal_integration_panel.findChild(
            aw.QDoubleSpinBox, "temporalIntegrationCutoffHz"
        )
        cutoff.setValue(150.0)
        assert combo.currentData() == "heatmap_raw"
        assert not window._temporal_integration_cache_valid()
        assert combo.findData("heatmap_temporal_p") == -1
        cutoff.setValue(200.0)
        assert window._temporal_integration_cache_valid()
        assert combo.findData("heatmap_temporal_p") >= 0
        missing = window._temporal_integration_panel.to_preset_value()
        missing["parameters"]["cutoff_hz"] = None
        assert window._temporal_integration_panel.set_from_preset(missing)
        assert not window._temporal_integration_cache_valid()
        assert window._temporal_integration_cache_persistence_variant() is None
    finally:
        window._shell_force_close = True
        window.close()
        set_language("ja")


def test_direct_calculate_rejects_unset_temporal_parameters(app, monkeypatch):
    set_language("ja")
    window = MainWindow()
    messages = []
    try:
        _enable_research(window)
        _install_valid_temporal_cache(window)
        preset = window._temporal_integration_panel.to_preset_value()
        preset["parameters"]["window_frames"] = None
        assert window._temporal_integration_panel.set_from_preset(preset)
        monkeypatch.setattr(
            QMessageBox, "information",
            staticmethod(lambda _parent, _title, message: messages.append(message)),
        )
        window._on_temporal_integration_calculate_requested()
        assert messages == ["時間窓と遮断周波数を撮影条件に合わせて設定してください。"]
        assert window._io_thread is None
    finally:
        window._shell_force_close = True
        window.close()
        set_language("ja")


def test_temporal_integration_rejects_results_without_correlation(
    app, monkeypatch,
):
    set_language("ja")
    window = MainWindow()
    warnings = []
    try:
        _enable_research(window)
        window._thread = None
        window._results = [_result(float(index)) for index in range(25)]
        for result in window._results:
            result.correlation[:] = np.nan
            result.backend = "muDIC/Global"
        window._spin_fps.setValue(2000.0)
        preset = window._temporal_integration_panel.to_preset_value()
        preset["parameters"].update({
            "enabled": True, "window_frames": 21, "cutoff_hz": 200.0,
        })
        assert window._temporal_integration_panel.set_from_preset(preset)
        monkeypatch.setattr(
            QMessageBox,
            "warning",
            staticmethod(
                lambda _parent, title, message: warnings.append((title, message))
            ),
        )

        class _MustNotStart:
            def __init__(self, *_args, **_kwargs):
                raise AssertionError(
                    "worker must not start without correlation values"
                )

        monkeypatch.setattr(aw, "_TemporalIntegrationWorker", _MustNotStart)

        window._on_temporal_integration_calculate_requested()

        # The reason is stated for any result without positive correlation
        # values, with the time-series filter as the next step.
        assert warnings == [(
            tr("時系列推定に必要な相関値がありません"),
            tr(
                "この結果には、相関重み付き時系列推定に必要な正の相関値がありません。\n"
                "時系列フィルタを使用してください。"
            ),
        )]
        assert window._io_thread is None
    finally:
        window._shell_force_close = True
        window.close()
        set_language("ja")


def test_filtered_subset_csv_rejects_frequency_filter_without_fps(
    app, monkeypatch,
):
    set_language("ja")
    window = MainWindow()
    warnings = []
    try:
        window._thread = None
        window._results = [_result(float(index)) for index in range(3)]
        window._spin_fps.setValue(0.0)
        window._chk_tf_lp.setChecked(True)
        monkeypatch.setattr(
            window, "_ask_subset_csv_options",
            lambda **options: ("filtered", options["default_components"]),
        )
        monkeypatch.setattr(
            QMessageBox, "warning",
            staticmethod(lambda _parent, title, message: warnings.append(
                (title, message))),
        )
        monkeypatch.setattr(
            QMessageBox, "question",
            staticmethod(lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("size confirmation must not open"))),
        )

        window._export_subset_csv()

        assert warnings and warnings[0][0] == "FPS 未設定"
        assert "再度出力" in warnings[0][1]
        assert window._io_thread is None
    finally:
        window._shell_force_close = True
        window.close()
        set_language("ja")


def test_per_subset_csv_passes_selected_temporal_results_to_export_worker(
    app, monkeypatch, tmp_path,
):
    set_language("ja")
    window = MainWindow()
    captured: dict[str, object] = {}
    save_dialog: dict[str, str] = {}
    original_worker = aw._SubsetCsvExportWorker

    class _Signal:
        def connect(self, _slot):
            return None

    class _Worker:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.exported = _Signal()
            self.failed = _Signal()
            self.finished = _Signal()

        def start(self):
            captured["started"] = True

    class _Loader:
        @staticmethod
        def raw_total_frames():
            return 123

        @staticmethod
        def close():
            return None

    try:
        _enable_research(window)
        window._loader = _Loader()
        raw, temporal = _install_valid_temporal_cache(window)
        assert "研究モードで時系列推定が計算済みなら" in (
            window._btn_export_subset_csv.toolTip()
        )
        assert (
            window._btn_export_subset_csv.accessibleDescription()
            == window._btn_export_subset_csv.toolTip()
        )
        window._sync_profile_display_modes(refresh_views=False)
        combo = window._combo_display_mode
        combo.setCurrentIndex(combo.findData("heatmap_temporal_p"))
        temporal_label = tr("相関重み付き時系列推定（計算済み）")

        def _choose(**options):
            items = [label for label, _key in options["state_items"]]
            default = options["default_idx"]
            assert temporal_label in items
            assert items[default] == temporal_label
            return "temporal_estimate", options["default_components"]

        def _save(_parent, _title, suggested, _filters):
            save_dialog["suggested"] = Path(suggested).name
            return str(tmp_path / save_dialog["suggested"]), "CSV"

        monkeypatch.setattr(window, "_ask_subset_csv_options", _choose)
        monkeypatch.setattr(
            QMessageBox, "question",
            staticmethod(lambda *_args, **_kwargs: QMessageBox.Yes),
        )
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", staticmethod(_save),
        )
        monkeypatch.setattr(aw, "_SubsetCsvExportWorker", _Worker)
        monkeypatch.setattr(window, "_begin_io_busy", lambda *_args: None)

        window._export_subset_csv()

        assert captured["started"] is True
        assert all(
            actual is expected
            for actual, expected in zip(captured["results"], temporal, strict=True)
        )
        assert captured["results"][0] is not raw[0]
        assert captured["export_state"] == "raw"
        assert captured["correction_params"] is None
        assert captured["movie_total_frame"] == 123
        # The selected components determine all three default names.
        components = captured["components"]
        suffix = ("displacement" if components == ("u", "v") else "strain"
                  if components == ("exx", "eyy", "exy", "e1", "e2", "gamma_max", "theta_p") else "components")
        assert save_dialog["suggested"] == f"dic_results_subset_{suffix}.csv"
        assert captured["csv_export_state"] == "temporal_estimate"
        request = {key: value for key, value in captured.items() if key not in ("parent", "started")}
        worker = original_worker(**request)
        failures = []
        worker.failed.connect(failures.append)
        worker.run()
        assert failures == []
        path = tmp_path / save_dialog["suggested"]
        assert Path(captured["out_path"]) == path and path.is_file()
        text = path.read_bytes().decode("cp932")
        assert "Components," + ";".join(components) + "\r\n" in text
        assert "Export State,temporal_estimate\r\n" in text
    finally:
        window._io_thread = None
        window._shell_force_close = True
        window.close()
        set_language("ja")
