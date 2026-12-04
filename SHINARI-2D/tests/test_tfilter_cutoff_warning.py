"""Check reporting of time-series filter cutoffs limited near Nyquist.

Cutoffs above 99% of the Nyquist frequency of the effective sampling rate
are lowered to that limit. Status labels and save-request metadata report
the cutoff actually used.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.core.dic_engine import DICResult
from src.core.temporal_filter import (
    TemporalFilterParameters,
    apply_to_1d_series,
    clamped_frequency_cutoffs,
    effective_cutoff_hz,
)
from src.gui.app_window import MainWindow
from src.i18n import tr


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _result(value: float = 0.0) -> DICResult:
    shape = (2, 2)
    zeros = np.zeros(shape, dtype=float)
    gx, gy = np.meshgrid(np.arange(2, dtype=float), np.arange(2, dtype=float))
    return DICResult(
        displacements=np.zeros(shape + (2,), dtype=float),
        correlation=np.ones(shape, dtype=float),
        exx=np.full(shape, value, dtype=float),
        eyy=zeros.copy(), exy=zeros.copy(), grid_x=gx, grid_y=gy,
    )


def _reveal(widget) -> None:
    """Make every tab page that contains ``widget`` current, so it is laid out."""

    from PySide6.QtWidgets import QStackedWidget, QTabWidget

    child, parent = widget, widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QStackedWidget):
            tabs = parent.parentWidget()
            if isinstance(tabs, QTabWidget):
                tabs.setCurrentWidget(child)
            else:
                parent.setCurrentWidget(child)
        child, parent = parent, parent.parentWidget()


def test_clamped_cutoffs_report_the_value_the_filter_uses() -> None:
    params = TemporalFilterParameters(
        enabled=True, lowpass_on=True, lowpass_hz=100.0,
    )

    lowered = clamped_frequency_cutoffs(params, 30.0)

    assert lowered == [{
        "filter": "lowpass",
        "requested_hz": 100.0,
        "used_hz": pytest.approx(14.85),
        "nyquist_hz": 15.0,
    }]
    # The report and the calculation share one rule: filtering with the
    # requested 100 Hz equals filtering with the reported cutoff.
    rng = np.random.default_rng(0)
    series = rng.normal(size=64)
    explicit = TemporalFilterParameters(
        enabled=True, lowpass_on=True,
        lowpass_hz=effective_cutoff_hz(100.0, 30.0),
    )
    np.testing.assert_array_equal(
        apply_to_1d_series(series, params, 30.0),
        apply_to_1d_series(series, explicit, 30.0),
    )
    # No lowered cutoff is reported below the limit or without a sampling rate.
    assert clamped_frequency_cutoffs(
        TemporalFilterParameters(enabled=True, lowpass_on=True, lowpass_hz=10.0),
        30.0,
    ) == []
    assert clamped_frequency_cutoffs(params, 0.0) == []


def test_applied_status_warns_and_names_the_used_cutoff(qapp) -> None:
    window = MainWindow()
    try:
        window._results = [_result(float(i)) for i in range(3)]
        window._spin_fps.setValue(30.0)
        window._chk_tf_lp.setChecked(True)
        assert window._spin_tf_lp_hz.value() == pytest.approx(100.0)
        key = window._tfilter_cache_key_now()
        window._tfilter_request_key = key

        window._on_tfilter_computed([_result(9.0) for _ in range(3)], key)

        status = window._lbl_tfilter_status.text()
        assert "遮断周波数を下げて適用" in status
        assert "✓" not in status
        note = window._lbl_tfilter_cutoff_note
        assert not note.isHidden()
        assert "100 Hz" in note.text()
        assert "15 Hz" in note.text()
        assert "14.85 Hz" in note.text()
        assert len(note.text().splitlines()) == 1
        # The full reason stays available as the tooltip.
        assert "99%" in note.toolTip() and "14.85 Hz" in note.toolTip()

        # The remaining low-pass note stays within two display lines
        # at the label's actual width.
        key = window._tfilter_cache_key_now()
        window._tfilter_request_key = key
        window._on_tfilter_computed([_result(9.0) for _ in range(3)], key)
        assert len(note.text().splitlines()) == 1
        window.resize(820, 620)
        window.show()
        _reveal(note)
        for _ in range(5):
            qapp.processEvents()
        width = note.width()
        assert width > 0
        from PySide6.QtGui import QFontMetrics
        metrics = QFontMetrics(note.font())
        for line in note.text().splitlines():
            rect = metrics.boundingRect(
                0, 0, width, 10_000, int(Qt.TextWordWrap), line
            )
            assert rect.height() <= 2 * metrics.lineSpacing(), line

        # The cutoff report contains the cutoff actually used.
        from src.core.temporal_filter import clamped_frequency_cutoffs as lowered
        recorded = lowered(
            window._temporal_filter_params(), window._tfilter_effective_fps()
        )
        assert [item["filter"] for item in recorded] == ["lowpass"]
        assert recorded[0]["used_hz"] == pytest.approx(14.85)

        current_key = window._tfilter_cache_key_now()
        window._tfilter_request_key = current_key
        window._on_tfilter_computed([_result(9.0) for _ in range(3)], current_key)
        assert not note.isHidden()

        # Changing the cutoff makes the result stale and removes the note.
        window._spin_tf_lp_hz.setValue(10.0)
        assert note.isHidden()

        key = window._tfilter_cache_key_now()
        window._tfilter_request_key = key
        window._on_tfilter_computed([_result(9.0) for _ in range(3)], key)
        assert "✓ 適用済み" in window._lbl_tfilter_status.text()
        assert note.isHidden()
    finally:
        # The window was shown; close it without the unsaved-results prompt.
        window._shell_force_close = True
        window.close()


@pytest.mark.parametrize("language", ["ja", "en"])
def test_applied_status_is_readable_in_full_in_the_sidebar(qapp, language) -> None:
    """The longest applied state wraps on its own line instead of being cut."""

    from src import i18n

    previous = i18n.get_language()
    i18n.set_language(language)
    window = MainWindow()
    try:
        window._results = [_result(float(i)) for i in range(300)]
        window._spin_fps.setValue(30.0)
        window._chk_tf_lp.setChecked(True)
        text, color = window._tfilter_applied_status(300, restored=True)
        status = window._lbl_tfilter_status
        status.setText(text)
        status.setStyleSheet(f"color: {color}; font-size: 11px;")
        window.resize(820, 620)
        window.show()
        _reveal(status)
        for _ in range(5):
            qapp.processEvents()

        assert status.wordWrap()
        # Its own row below the button, not squeezed next to it.
        button = window._btn_tfilter_apply
        assert status.geometry().top() >= button.geometry().bottom()
        width = status.width()
        assert width > 0
        # The label has the height requested for text at its current width.
        assert status.height() >= status.heightForWidth(width)
    finally:
        window._shell_force_close = True
        window.close()
        i18n.set_language(previous)


def test_batch_csv_filter_reports_lowered_cutoff() -> None:
    from src.gui.batch_panel import _batch_tfilter_cutoff_warning

    preset = {
        "tf_apply_on_output": True,
        "tf_lp_on": True,
        "tf_lp_hz": 100.0,
    }
    # 60 images/s sampled every second image -> 30 images/s, Nyquist 15 Hz.
    warning = _batch_tfilter_cutoff_warning(preset, fps=60.0, frame_step=2)
    assert "100 Hz" in warning and "14.85 Hz" in warning
    assert _batch_tfilter_cutoff_warning(preset, fps=1000.0, frame_step=1) == ""
    assert _batch_tfilter_cutoff_warning(
        {**preset, "tf_apply_on_output": False}, fps=60.0, frame_step=2,
    ) == ""


def _moving_results(count: int, fps: float) -> list[DICResult]:
    """Frames whose u displacement is a noisy 12 Hz sine sampled at ``fps``."""

    rng = np.random.default_rng(5)
    t = np.arange(count) / fps
    u = np.sin(2.0 * np.pi * 12.0 * t) + 0.2 * rng.normal(size=count)
    shape = (2, 2)
    gx, gy = np.meshgrid(np.arange(2, dtype=float), np.arange(2, dtype=float))
    out = []
    for value in u:
        disp = np.zeros(shape + (2,), dtype=float)
        disp[..., 0] = value
        out.append(DICResult(
            displacements=disp,
            correlation=np.ones(shape, dtype=float),
            exx=np.zeros(shape, dtype=float),
            eyy=np.zeros(shape, dtype=float),
            exy=np.zeros(shape, dtype=float),
            grid_x=gx, grid_y=gy,
        ))
    return out


def test_graph_preview_uses_the_rate_of_apply_to_all_results(qapp) -> None:
    """With an analysis frame interval of 2, preview and full apply agree."""

    from src.core.temporal_filter import apply_temporal_filter
    from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog

    capture_fps, frame_step = 60.0, 2
    effective_fps = capture_fps / frame_step
    # Result frames are every second captured image: 30 samples per second.
    results = _moving_results(64, effective_fps)
    dialog = SubsetTimeSeriesDialog()
    try:
        dialog._plot_settings.x_axis_mode = "frame"
        for lowpass_hz, lowered_expected in ((10.0, False), (20.0, True)):
            params = TemporalFilterParameters(
                enabled=True, lowpass_on=True, lowpass_hz=lowpass_hz,
            )
            dialog.update_filter(params, fps=capture_fps, redraw=False)
            dialog.update_subset(
                results, 0, 0, field="u", fps=capture_fps,
                frame_offset=0, frame_step=frame_step, first_rel_idx=1,
            )

            preview = dialog._filtered_series(0, 0, "u")
            applied = apply_temporal_filter(
                results, params, fps=effective_fps,
                recompute_strain_from_displacement=True,
            )
            np.testing.assert_allclose(
                preview,
                [r.displacements[0, 0, 0] for r in applied],
                rtol=1e-9, atol=1e-12,
            )
            # The preview must not filter at the capture rate itself.
            at_capture_rate = apply_to_1d_series(
                [r.displacements[0, 0, 0] for r in results], params, capture_fps,
            )
            assert not np.allclose(preview, at_capture_rate)

            state = dialog._lbl_filter_state
            assert ("遮断周波数を下げて計算" in state.text()) is lowered_expected
            if lowered_expected:
                # Same lowered cutoff as the main window reports: 14.85 Hz.
                assert "14.85 Hz" in state.toolTip()
                assert clamped_frequency_cutoffs(params, effective_fps)[0][
                    "used_hz"
                ] == pytest.approx(14.85)

        dialog._show_filter_dialog()
        # The dialog states the sampling frequency in Hz (30) next to the
        # capture rate in fps (60) and the analysis frame interval (2).
        assert dialog._filter_dialog._lbl_sampling.text() == tr(
            "サンプリング周波数: {fps:g} Hz（撮影速度{capture:g} fps、"
            "解析のフレーム間隔{step}）"
        ).format(fps=effective_fps, capture=capture_fps, step=frame_step)
        dialog._filter_dialog.close()
    finally:
        dialog.close()


def test_graph_status_keeps_the_warning_after_apply_to_all_results(qapp) -> None:
    """Applying to all results must not turn the lowered-cutoff warning off."""

    from src.core.temporal_filter import apply_temporal_filter
    from src.gui import theme
    from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog

    fps = 30.0
    results = _moving_results(64, fps)
    dialog = SubsetTimeSeriesDialog()
    try:
        dialog._plot_settings.x_axis_mode = "frame"
        state = dialog._lbl_filter_state
        for lowpass_hz, lowered_expected in ((100.0, True), (10.0, False)):
            params = TemporalFilterParameters(
                enabled=True, lowpass_on=True, lowpass_hz=lowpass_hz,
            )
            dialog.update_filter(params, fps=fps, redraw=False)
            dialog.update_subset(
                results, 0, 0, field="u", fps=fps,
                frame_offset=0, frame_step=1, first_rel_idx=1,
            )
            assert ("遮断周波数を下げて計算" in state.text()) is lowered_expected

            applied = apply_temporal_filter(
                results, params, fps=fps,
                recompute_strain_from_displacement=True,
            )
            main_window_report = clamped_frequency_cutoffs(params, fps)
            for reported in (main_window_report, None):
                dialog.update_filter(
                    params, fps=fps, filtered_results=applied,
                    filtered_lowered_cutoffs=reported,
                )
                assert dialog._full_filter_active()
                assert "全解析結果へ適用済み" in state.text()
                assert ("遮断周波数を下げて計算" in state.text()) is lowered_expected
                warn = theme.c("status_warn")
                assert (warn in state.styleSheet()) is lowered_expected
                if lowered_expected:
                    assert "14.85 Hz" in state.toolTip()
    finally:
        dialog.close()


def test_graph_status_counts_only_filters_that_are_applied(qapp) -> None:
    """Ignore old options and count only supported filters with a usable rate."""

    from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog

    results = _moving_results(64, 30.0)
    dialog = SubsetTimeSeriesDialog()
    try:
        dialog._plot_settings.x_axis_mode = "frame"
        state = dialog._lbl_filter_state
        legacy = TemporalFilterParameters(
            enabled=True, detrend_on=True, highpass_on=True, highpass_hz=2.0,
            moving_avg_on=True, moving_avg_window=3,
        )
        dialog.update_filter(legacy, fps=30.0, redraw=False)
        dialog.update_subset(
            results, 0, 0, field="u", fps=30.0,
            frame_offset=0, frame_step=1, first_rel_idx=1,
        )
        assert "（1処理）" in state.text()
        assert "トレンド" not in state.toolTip()
        assert "ハイパス" not in state.toolTip()
        legacy_series = dialog._filtered_series(0, 0, "u")
        dialog.update_filter(TemporalFilterParameters(
            enabled=True, moving_avg_on=True, moving_avg_window=3), fps=30.0)
        np.testing.assert_array_equal(legacy_series, dialog._filtered_series(0, 0, "u"))

        # Low-pass alone has no effect without a capture rate.
        dialog.update_filter(TemporalFilterParameters(
            enabled=True, lowpass_on=True, lowpass_hz=5.0), fps=None, redraw=False)
        dialog.update_subset(
            results, 0, 0, field="u", fps=None,
            frame_offset=0, frame_step=1, first_rel_idx=1,
        )
        assert "撮影速度が未設定" in state.text()
        assert "処理）" not in state.text()
        assert "未適用（撮影速度が未設定）: ローパス" in state.toolTip()
        assert "適用順" not in state.toolTip()

        # Median and low-pass: only the median is applied and counted.
        dialog.update_filter(TemporalFilterParameters(
            enabled=True, median_on=True, median_window=3,
            lowpass_on=True, lowpass_hz=5.0), fps=None, redraw=False)
        dialog.update_subset(
            results, 0, 0, field="u", fps=None,
            frame_offset=0, frame_step=1, first_rel_idx=1,
        )
        assert "（1処理）" in state.text()
        tooltip = state.toolTip()
        assert "適用順: メディアン" in tooltip
        assert "未適用（撮影速度が未設定）: ローパス" in tooltip

        # With a capture rate both are applied and counted as before.
        dialog.update_subset(
            results, 0, 0, field="u", fps=30.0,
            frame_offset=0, frame_step=1, first_rel_idx=1,
        )
        assert "（2処理）" in state.text()
        assert "未適用" not in state.toolTip()

        # A removed high-pass name must not leak into either language.
        from src import i18n
        both = TemporalFilterParameters(
            enabled=True, highpass_on=True, highpass_hz=2.0,
            lowpass_on=True, lowpass_hz=5.0,
        )
        dialog.update_filter(both, fps=None, redraw=False)
        dialog.update_subset(
            results, 0, 0, field="u", fps=None,
            frame_offset=0, frame_step=1, first_rel_idx=1,
        )
        assert "未適用（撮影速度が未設定）: ローパス" in state.toolTip()
        assert "ハイパス" not in state.toolTip()
        previous = i18n.get_language()
        i18n.set_language("en")
        try:
            dialog.update_subset(
                results, 0, 0, field="u", fps=None,
                frame_offset=0, frame_step=1, first_rel_idx=1,
            )
            tooltip = state.toolTip()
            assert "Low-pass" in tooltip
            assert "High-pass" not in tooltip
            assert "・" not in tooltip
        finally:
            i18n.set_language(previous)
    finally:
        dialog.close()


def test_lowered_cutoff_tooltip_names_the_lowpass_filter(qapp) -> None:
    """An ignored legacy high-pass cutoff must not be labelled as low-pass."""

    from src.gui.subset_timeseries_dialog import SubsetTimeSeriesDialog

    results = _moving_results(64, 30.0)
    dialog = SubsetTimeSeriesDialog()
    try:
        dialog._plot_settings.x_axis_mode = "frame"
        dialog.update_filter(
            TemporalFilterParameters(
                enabled=True, highpass_on=True, highpass_hz=20.0,
                lowpass_on=True, lowpass_hz=40.0,
            ),
            fps=30.0, redraw=False,
        )
        dialog.update_subset(
            results, 0, 0, field="u", fps=30.0,
            frame_offset=0, frame_step=1, first_rel_idx=1,
        )
        tooltip = dialog._lbl_filter_state.toolTip()
        assert "ハイパス" not in tooltip
        assert "ローパスの遮断周波数20 Hz" not in tooltip
        assert "ローパスの遮断周波数40 Hz" in tooltip
        assert "サンプリング周波数30 Hzの半分" in tooltip
        assert tooltip.count("14.85 Hz") == 1
    finally:
        dialog.close()


def test_saved_filter_metadata_records_lowered_cutoff(qapp, tmp_path, monkeypatch) -> None:
    """The save request carries the used cutoff; no project file is written."""
    window = MainWindow()
    try:
        window._results = [_result(float(i)) for i in range(3)]
        window._spin_fps.setValue(30.0)
        window._chk_tf_lp.setChecked(True)
        key = window._tfilter_cache_key_now()
        window._tfilter_request_key = key
        window._on_tfilter_computed([_result(9.0) for _ in range(3)], key)

        captured = {}

        def _capture(_window, snapshot):
            # Record the save request and refuse the lock, so nothing is written.
            captured["meta"] = snapshot.tfilter_meta
            return False

        import src.gui.app_window as app_window_module

        monkeypatch.setattr(
            app_window_module, "acquire_project_save_ui_lock", _capture
        )
        window._save_project_to(str(tmp_path / "p.dicproj"))

        lowered = captured["meta"]["lowered_frequency_cutoffs"]
        assert lowered[0]["filter"] == "lowpass"
        assert lowered[0]["used_hz"] == pytest.approx(14.85)
    finally:
        window.close()
