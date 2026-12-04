"""Keep subset graphs usable while corrected and derived results are prepared."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.dic_engine import DICResult
from src.core.temporal_filter import TemporalFilterParameters
from src.gui.ui_profile import UiProfile


def _results(values=(1.0, 2.0, 3.0)):
    grid_x, grid_y = np.meshgrid(np.arange(2), np.arange(2))
    out = []
    for value in values:
        field = np.full((2, 2), value, dtype=np.float64)
        out.append(DICResult(
            displacements=np.stack((field, 2.0 * field), axis=-1),
            correlation=np.full((2, 2), 0.8),
            exx=field * 0.01,
            eyy=field * 0.02,
            exy=np.zeros((2, 2)),
            grid_x=grid_x.astype(np.float64),
            grid_y=grid_y.astype(np.float64),
        ))
    return out


def _prepare(window, monkeypatch, *, multi=False):
    # Corrected choices are available only under an effective setting.
    window._chk_correction.setChecked(True)
    raw = _results()
    window._thread = None
    window._results = raw
    window._result_strain_measure_value = "engineering"
    window._viewport.set_subset_picking_enabled(
        True, raw[0].grid_x, raw[0].grid_y)
    combo = window._combo_display_mode
    blocked = combo.blockSignals(True)
    combo.setCurrentIndex(combo.findData("subset_corrected"))
    combo.blockSignals(blocked)
    monkeypatch.setattr(window, "_update_display", lambda: None)
    monkeypatch.setattr(window, "_selected_overlay_key", lambda: "u")
    monkeypatch.setattr(window, "_tfilter_cache_valid", lambda: False)
    monkeypatch.setattr(
        window, "_temporal_filter_params",
        lambda: TemporalFilterParameters(enabled=False))
    starts = []
    monkeypatch.setattr(
        window, "_start_corrected_results_worker",
        lambda *args, **kwargs: starts.append((args, kwargs)))
    monkeypatch.setattr(
        window, "_apply_measure_to_results_for_dialog", lambda results: results)
    window._on_subset_right_clicked(0, 0)
    if multi:
        window._viewport.add_pin(1, 1)
        window._on_subset_add_clicked(1, 1)
    return raw, window._subset_ts_dialog, starts


@pytest.mark.parametrize("multi", [False, True])
def test_graph_opens_with_raw_values_before_correction(
        main_window, monkeypatch, multi):
    raw, dialog, starts = _prepare(main_window, monkeypatch, multi=multi)

    assert dialog is not None and dialog.isVisible()
    assert dialog._results is raw
    assert dialog._base_label == "Raw"
    assert dialog._chk_raw.text() == "元データ"
    assert not main_window._busy.is_active()
    assert starts and all(call[1].get("silent") is True for call in starts)
    assert len(dialog._ax.lines) == (2 if multi else 1)
    for line in dialog._ax.lines:
        np.testing.assert_array_equal(line.get_ydata(), [1.0, 2.0, 3.0])


@pytest.mark.parametrize("multi", [False, True])
def test_late_correction_updates_graph_without_resetting_user_selection(
        main_window, monkeypatch, multi):
    raw, dialog, _ = _prepare(main_window, monkeypatch, multi=multi)
    dialog._combo_field.setCurrentIndex(dialog._combo_field.findData("v"))
    dialog._zoom_xlim = (1.2, 2.4)
    dialog._zoom_ylim = (10.0, 30.0)
    dialog._fps_user_overridden = True
    dialog._fps = 40.0
    corrected = _results((10.0, 20.0, 30.0))
    cache_key = main_window._corrected_dialog_cache_key(raw)

    main_window._on_corrected_results_ready(cache_key, corrected)

    assert main_window._subset_ts_dialog is dialog
    assert dialog._results is corrected
    assert dialog._base_label == "Corrected"
    assert dialog._chk_raw.text() == "補正後"
    assert dialog._field == "v"
    assert dialog._zoom_xlim == (1.2, 2.4)
    assert dialog._zoom_ylim == (10.0, 30.0)
    assert dialog._fps == 40.0
    assert main_window._viewport.pins() == (
        [(0, 0), (1, 1)] if multi else [(0, 0)])
    for line in dialog._ax.lines:
        np.testing.assert_array_equal(line.get_ydata(), [20.0, 40.0, 60.0])


@pytest.mark.parametrize("multi", [False, True])
def test_pending_strain_conversion_shows_stored_values_with_correct_label(
        main_window, monkeypatch, multi):
    raw, dialog, _ = _prepare(main_window, monkeypatch, multi=multi)
    monkeypatch.setattr(main_window, "_strain_measure", lambda: "green_lagrange")
    monkeypatch.setattr(
        main_window, "_apply_measure_to_results_for_dialog", lambda results: None)
    dialog._combo_field.setCurrentIndex(dialog._combo_field.findData("exx"))
    dialog._plot_settings.strain_unit = "ε"
    main_window._refresh_subset_dialog_if_open()

    assert dialog._results is raw
    assert dialog._strain_measure == "engineering"
    assert "Small strain" in dialog._ax.get_ylabel()
    for line in dialog._ax.lines:
        np.testing.assert_allclose(line.get_ydata(), [0.01, 0.02, 0.03])

    dialog._zoom_xlim = (1.1, 2.5)
    dialog._zoom_ylim = (0.01, 0.03)
    converted = _results((2.0, 3.0, 4.0))
    monkeypatch.setattr(
        main_window, "_apply_measure_to_results_for_dialog",
        lambda results: converted)
    main_window._refresh_subset_dialog_if_open()

    assert dialog._results is converted
    assert dialog._strain_measure == "green_lagrange"
    assert "Green-Lagrange strain" in dialog._ax.get_ylabel()
    assert dialog._field == "exx"
    assert dialog._zoom_xlim == (1.1, 2.5)
    assert dialog._zoom_ylim == (0.01, 0.03)


@pytest.mark.parametrize("multi", [False, True])
def test_pending_conversion_does_not_mix_filtered_strain_definitions(
        main_window, monkeypatch, multi):
    raw, dialog, _ = _prepare(main_window, monkeypatch, multi=multi)
    filtered = _results((5.0, 6.0, 7.0))
    main_window._tfilter_cache = filtered
    monkeypatch.setattr(main_window, "_tfilter_cache_valid", lambda: True)
    monkeypatch.setattr(main_window, "_tfilter_lowered_cutoffs", lambda: [])
    monkeypatch.setattr(main_window, "_strain_measure", lambda: "green_lagrange")
    monkeypatch.setattr(
        main_window, "_temporal_filter_params",
        lambda: TemporalFilterParameters(
            enabled=True, median_on=True, median_window=3))
    calls = []

    def pending_conversion(results):
        calls.append(results)
        # A converted filter cache could finish before the base-series cache.
        return None if results is raw else _results((50.0, 60.0, 70.0))

    monkeypatch.setattr(
        main_window, "_apply_measure_to_results_for_dialog", pending_conversion)
    dialog._combo_field.setCurrentIndex(dialog._combo_field.findData("exx"))
    dialog._plot_settings.strain_unit = "ε"
    main_window._refresh_subset_dialog_if_open()

    assert calls == [raw]
    assert dialog._strain_measure == "engineering"
    np.testing.assert_allclose(
        dialog._filtered_series(0, 0, "exx"), [0.05, 0.06, 0.07])
    assert dialog._full_filter_active()
    assert dialog._filtered_label_for_user() == "フィルタ後"


@pytest.mark.parametrize("multi", [False, True])
def test_raw_preview_remains_labelled_as_preview_until_full_filter_is_ready(
        main_window, monkeypatch, multi):
    raw, dialog, _ = _prepare(main_window, monkeypatch, multi=multi)
    monkeypatch.setattr(
        main_window, "_temporal_filter_params",
        lambda: TemporalFilterParameters(
            enabled=True, median_on=True, median_window=3))
    main_window._refresh_subset_dialog_if_open()

    assert dialog._results is raw
    assert dialog._base_label == "Raw"
    assert dialog._filter_active()
    assert not dialog._full_filter_active()
    assert dialog._filtered_label_for_user() == "フィルタプレビュー"
    assert any("フィルタプレビュー" in line.get_label()
               for line in dialog._ax.lines)


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("raw_mode, corrected_mode", [
    ("heatmap_raw", "heatmap_corrected"),
    ("subset_after", "subset_corrected"),
])
def test_correction_toggle_preserves_raw_display_and_hides_unavailable_corrected(
        main_window, monkeypatch, multi, raw_mode, corrected_mode):
    raw, dialog, _ = _prepare(main_window, monkeypatch, multi=multi)
    corrected = _results((10.0, 20.0, 30.0))
    main_window._on_corrected_results_ready(
        main_window._corrected_dialog_cache_key(raw), corrected)
    combo = main_window._combo_display_mode
    combo.setCurrentIndex(combo.findData(raw_mode))
    main_window._on_display_mode_changed()

    assert main_window._chk_correction.isChecked()
    assert dialog._results is raw
    assert dialog._base_label == "Raw"
    main_window._chk_correction.setChecked(False)
    assert combo.currentData() == raw_mode
    main_window._chk_correction.setChecked(True)
    assert combo.currentData() == raw_mode
    assert dialog._results is raw
    assert dialog._base_label == "Raw"
    corrected_index = combo.findData(corrected_mode)
    assert corrected_index >= 0
    combo.setCurrentIndex(corrected_index)
    assert combo.currentData() == corrected_mode
    assert dialog._results is corrected
    assert dialog._base_label == "Corrected"
    main_window._chk_correction.setChecked(False)
    assert combo.currentData() == raw_mode
    assert dialog._results is raw
    assert dialog._base_label == "Raw"
    # Background completion must never turn a deliberately raw graph into a
    # corrected graph simply because the alternative series is now available.
    main_window._on_corrected_results_ready(
        main_window._corrected_dialog_cache_key(raw), corrected)
    assert dialog._results is raw
    assert dialog._base_label == "Raw"


@pytest.mark.parametrize("mode", [
    "heatmap_raw", "heatmap_corrected", "subset_after", "subset_corrected",
])
def test_explicit_display_selection_preserves_correction_control(
        main_window, monkeypatch, mode):
    _prepare(main_window, monkeypatch)
    old = main_window._chk_correction.isChecked()
    changes = []
    monkeypatch.setattr(main_window, "_invalidate_optimizer_authority",
                        lambda: changes.append(True))
    index = main_window._combo_display_mode.findData(mode)
    assert index >= 0
    main_window._combo_display_mode.setCurrentIndex(index)
    main_window._on_display_mode_changed()
    assert old is True
    assert main_window._chk_correction.isChecked() is old
    assert changes == []


@pytest.mark.parametrize("enabled", [False, True])
def test_preset_preserves_available_display_and_falls_back_when_unavailable(
        main_window, monkeypatch, enabled):
    raw, dialog, _ = _prepare(main_window, monkeypatch)
    corrected = _results((10.0, 20.0, 30.0))
    main_window._on_corrected_results_ready(
        main_window._corrected_dialog_cache_key(raw), corrected)
    preset = main_window._preset_dict()
    preset["correction_enabled"] = enabled
    # Presets restore settings without replacing an available display choice.
    # An OFF/OFF preset removes a previously selected corrected choice.
    # Also cover restore when setChecked emits no signal.
    checkbox = main_window._chk_correction
    blocked = checkbox.blockSignals(True)
    checkbox.setChecked(enabled)
    checkbox.blockSignals(blocked)
    combo = main_window._combo_display_mode
    blocked = combo.blockSignals(True)
    combo.setCurrentIndex(combo.findData(
        "subset_after" if enabled else "subset_corrected"))
    combo.blockSignals(blocked)

    assert main_window._apply_preset(preset)
    main_window._refresh_subset_dialog_if_open()

    assert checkbox.isChecked() is enabled
    assert combo.currentData() == "subset_after"
    assert dialog._base_label == "Raw"
    assert dialog._results is raw
    assert (combo.findData("subset_corrected") >= 0) is enabled


@pytest.mark.parametrize("corrected", [False, True])
def test_filtered_view_uses_actual_source_correction_and_does_not_enable_it(
        main_window, monkeypatch, corrected):
    raw, dialog, _ = _prepare(main_window, monkeypatch)
    source = _results((10.0, 20.0, 30.0))
    main_window._on_corrected_results_ready(
        main_window._corrected_dialog_cache_key(raw), source)
    main_window._chk_correction.setChecked(corrected)
    monkeypatch.setattr(main_window, "_tfilter_cache_valid", lambda: True)
    monkeypatch.setattr(main_window, "_tfilter_lowered_cutoffs", lambda: [])
    main_window._tfilter_cache = _results((40.0, 50.0, 60.0))
    monkeypatch.setattr(main_window, "_temporal_filter_params", lambda:
        TemporalFilterParameters(enabled=True, median_on=True, median_window=3))
    main_window._sync_profile_display_modes(refresh_views=False)
    combo = main_window._combo_display_mode
    combo.setCurrentIndex(combo.findData("heatmap_filtered"))

    assert main_window._chk_correction.isChecked() is corrected
    assert dialog._results is (source if corrected else raw)
    assert dialog._base_label == ("Corrected" if corrected else "Raw")
    assert dialog._full_filter_active()
    assert dialog._chk_filtered.text() == "フィルタ後"


def _enable_incompressible_component(window, field):
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    window._chk_incompressibility.setChecked(True)
    formula = "finite" if field == "ezz_finite" else "linear"
    combo = window._combo_incomp_formula
    combo.setCurrentIndex(combo.findData(formula))


@pytest.mark.parametrize("field", ["ezz", "ezz_finite", "gamma_eq"])
@pytest.mark.parametrize("multi", [False, True])
def test_engineering_component_survives_late_corrected_conversion(
        main_window, monkeypatch, field, multi):
    _enable_incompressible_component(main_window, field)
    raw, dialog, _ = _prepare(main_window, monkeypatch, multi=multi)
    main_window._result_strain_measure_value = "true"
    monkeypatch.setattr(main_window, "_strain_measure", lambda: "engineering")
    raw_engineering = _results((2.0, 3.0, 4.0))
    corrected = _results((5.0, 6.0, 7.0))
    corrected_engineering = _results((8.0, 9.0, 10.0))
    ready = {"corrected": False}

    def converted(results):
        if results is corrected:
            return corrected_engineering if ready["corrected"] else None
        return raw_engineering

    monkeypatch.setattr(main_window, "_apply_measure_to_results_for_dialog", converted)
    cache_requests = []

    def raw_cache(results, measure, sig):
        cache_requests.append((results, measure, sig))
        return raw_engineering if results is raw else None

    monkeypatch.setattr(main_window, "_cached_finite_strain_results", raw_cache)
    main_window._refresh_subset_dialog_if_open()
    dialog._combo_field.setCurrentIndex(dialog._combo_field.findData(field))
    dialog._zoom_xlim = (1.2, 2.4)
    dialog._zoom_ylim = (-0.1, 0.1)

    main_window._on_corrected_results_ready(
        main_window._corrected_dialog_cache_key(raw), corrected)

    assert dialog._results is raw_engineering
    assert dialog._base_label == "Raw"
    assert dialog._field == field
    assert dialog._strain_measure == "engineering"
    assert dialog._zoom_xlim == (1.2, 2.4)
    assert dialog._zoom_ylim == (-0.1, 0.1)
    assert cache_requests[-1][0] is raw
    assert cache_requests[-1][1] == "engineering"
    assert cache_requests[-1][2] == main_window._strain_measure_params()

    ready["corrected"] = True
    main_window._refresh_subset_dialog_if_open()

    assert dialog._results is corrected_engineering
    assert dialog._base_label == "Corrected"
    assert dialog._field == field
    assert dialog._zoom_xlim == (1.2, 2.4)
    assert dialog._zoom_ylim == (-0.1, 0.1)


@pytest.mark.parametrize("field", ["ezz", "ezz_finite", "gamma_eq"])
@pytest.mark.parametrize("change_field_while_waiting", [False, True])
def test_initial_engineering_component_wait_preserves_user_choice(
        main_window, monkeypatch, field, change_field_while_waiting):
    _enable_incompressible_component(main_window, field)
    raw, previous, _ = _prepare(main_window, monkeypatch)
    previous.close()
    main_window._result_strain_measure_value = "green_lagrange"
    monkeypatch.setattr(main_window, "_strain_measure", lambda: "engineering")
    monkeypatch.setattr(main_window, "_selected_overlay_key", lambda: field)
    monkeypatch.setattr(
        main_window, "_apply_measure_to_results_for_dialog", lambda results: None)

    main_window._on_subset_right_clicked(0, 0)
    dialog = main_window._subset_ts_dialog

    assert dialog._field == field
    assert dialog._combo_field.currentData() == field
    assert dialog._strain_measure == "green_lagrange"
    assert dialog._pending_strain_measure == "engineering"
    assert len(dialog._ax.lines) == 0
    assert dialog._lbl_info.text() == (
        "選択したひずみを計算中です。変位・相関は表示できます。")
    if change_field_while_waiting:
        dialog._combo_field.setCurrentIndex(dialog._combo_field.findData("u"))
        np.testing.assert_array_equal(
            dialog._ax.lines[0].get_ydata(), [1.0, 2.0, 3.0])
    dialog._zoom_xlim = (1.2, 2.4)
    dialog._zoom_ylim = (-0.1, 0.1)
    converted = _results((4.0, 5.0, 6.0))
    monkeypatch.setattr(
        main_window, "_apply_measure_to_results_for_dialog",
        lambda results: converted)
    main_window._refresh_subset_dialog_if_open()

    assert dialog._results is converted
    assert dialog._field == ("u" if change_field_while_waiting else field)
    assert dialog._pending_strain_measure is None
    assert dialog._strain_measure == "engineering"
    assert len(dialog._ax.lines) == 1
    assert dialog._zoom_xlim == (1.2, 2.4)
    assert dialog._zoom_ylim == (-0.1, 0.1)


@pytest.mark.parametrize("multi", [False, True])
def test_corrected_graph_receives_the_tracking_only_series(
        main_window, monkeypatch, multi):
    raw, dialog, _ = _prepare(main_window, monkeypatch, multi=multi)
    # The base is still the raw series while correction is prepared.
    assert dialog._base_label == "Raw"
    assert dialog._unprocessed_results is None

    corrected = _results((10.0, 20.0, 30.0))
    main_window._on_corrected_results_ready(
        main_window._corrected_dialog_cache_key(raw), corrected)
    assert dialog._results is corrected
    assert dialog._base_label == "Corrected"
    tracking = dialog._unprocessed_results
    assert tracking is not None and len(tracking) == len(corrected)
    for got, want in zip(tracking, raw):
        np.testing.assert_array_equal(got.displacements, want.displacements)

    # With both boxes off the graph draws the raw values.
    dialog._chk_raw.setChecked(False)
    assert not dialog._chk_raw.isChecked()
    lines = [line for line in dialog._ax.get_lines()
             if line is not dialog._cursor_line]
    assert len(lines) == (2 if multi else 1)
    for line in lines:
        np.testing.assert_array_equal(line.get_ydata(), [1.0, 2.0, 3.0])

    # A raw display mode passes no separate tracking-only series.
    combo = main_window._combo_display_mode
    combo.setCurrentIndex(combo.findData("subset_after"))
    main_window._on_display_mode_changed()
    assert dialog._results is raw
    assert dialog._base_label == "Raw"
    assert dialog._unprocessed_results is None
    assert dialog._chk_raw.isChecked()


def test_tracking_only_series_choice_follows_the_base_series():
    from types import SimpleNamespace

    from src.gui.app_window import MainWindow

    raw = _results()
    measured = _results((4.0, 5.0, 6.0))
    calls = []

    def stub(answer):
        def convert(results):
            calls.append(results)
            return answer
        return SimpleNamespace(_apply_measure_to_results_for_dialog=convert)

    choose = MainWindow._subset_dialog_unprocessed_results
    # The base already is the tracking-only series.
    assert choose(stub(measured), raw, "Raw", None) is None
    assert choose(stub(measured), raw, "Raw", measured) is None
    assert calls == []
    # The base is shown unconverted while its conversion is prepared.
    assert choose(stub(measured), raw, "Corrected", None) is raw
    assert calls == []
    # Otherwise the raw series in the selected measure, or None while it is
    # being prepared.
    assert choose(stub(measured), raw, "Corrected", _results()) is measured
    assert choose(stub(None), raw, "Confidence temporal DIC", _results()) is None
    assert calls == [raw, raw]
