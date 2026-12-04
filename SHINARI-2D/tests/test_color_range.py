"""The default color range: worked out per field from the results, zero-centered."""
from __future__ import annotations

import numpy as np
import pytest

from src.core.dic_engine import DICResult
from src.gui import app_window as window_module
from src.gui import color_range
from src.gui import display_cache_ui
from src.gui.color_range import (
    field_color_range, nice_upper_limit, sample_positions, series_color_range,
)


def make_result(scale=1.0, shape=(8, 10)):
    rows, cols = shape
    x, y = np.meshgrid(np.arange(cols) * 5.0 + 20, np.arange(rows) * 5.0 + 20)
    ramp = np.linspace(-1.0, 1.0, rows * cols).reshape(shape)
    return DICResult(
        np.stack([ramp * 12.0 * scale, ramp * 3.0 * scale], -1),
        np.linspace(0.7, 1.0, rows * cols).reshape(shape),
        ramp * 0.1 * scale, ramp * 0.02 * scale, ramp * 0.005 * scale,
        x, y, backend="test",
    )


def install(window, results):
    window._results = results
    window._results_generation += 1
    window._current_result = results[-1]


def select(window, key):
    window._combo_overlay.setCurrentIndex(window._combo_overlay.findData(key))


def draw(window, key):
    """Do what a heatmap redraw does with the field's range."""
    data = getattr(window._current_result, key)
    window._update_stats_label(data)
    window._update_colorbar(data, key)


def boxes(window):
    return window._spin_cbar_min.value(), window._spin_cbar_max.value()


@pytest.mark.parametrize("value,expected", [
    (0.0011, 0.0012), (0.03, 0.03), (0.031, 0.04), (1.0, 1.0), (1.01, 1.2), (1.3, 1.5),
    (1.9, 2.0), (2.2, 2.5), (2.7, 3.0), (3.5, 4.0), (4.5, 5.0), (5.5, 6.0), (7.0, 8.0),
    (8.1, 10.0), (9.0e5, 1.0e6), (0.0123, 0.015),
])
def test_range_ends_are_round_numbers(value, expected):
    assert nice_upper_limit(value) == expected


@pytest.mark.parametrize("value", [0.05, 0.015, 0.0012])
def test_float32_noise_above_a_round_number_is_that_number(value):
    assert nice_upper_limit(float(np.float32(value))) == value


@pytest.mark.parametrize("key", ["exx", "eyy", "exy", "e1", "e2", "ezz", "ezz_finite", "u", "v"])
def test_signed_fields_are_centered_on_zero(key):
    values = np.concatenate([np.linspace(0.0, 0.01, 1000), np.linspace(-0.02, 0.0, 1000)])
    low, high = field_color_range(key, values)
    assert low == -high
    assert high == pytest.approx(0.02)


def test_outliers_do_not_stretch_the_range():
    values = np.linspace(-0.02, 0.02, 10_000)
    values[:50] = 5.0
    assert field_color_range("exx", values) == (-0.02, 0.02)


def test_equivalent_strain_starts_at_zero():
    assert field_color_range("gamma_eq", np.linspace(0.0, 0.1, 1000)) == (0.0, 0.1)


def test_correlation_runs_from_its_lower_percentile_to_one():
    values = np.linspace(0.8, 1.0, 1001)
    low, high = field_color_range("correlation", values)
    assert high == 1.0
    assert low == 0.8
    # Whatever the values, the two ends never meet.
    assert field_color_range("correlation", np.ones(50)) == (0.99, 1.0)


def test_principal_angle_has_the_whole_fixed_range_in_degrees():
    assert field_color_range("theta_p", np.full(4, 3.0)) == (-90.0, 90.0)
    # The product's angle reaches both ends of this range.
    result = make_result()
    result.exy[:] = 0.0
    result.exx[:] = -0.1
    result.eyy[:] = 0.1
    result.exy[0, 0] = 1e-12
    result.exy[0, 1] = -1e-12
    assert np.nanmax(np.abs(result.theta_p)) == pytest.approx(90.0)


def test_no_finite_value_gives_no_range():
    assert field_color_range("exx", np.full((3, 3), np.nan)) is None
    assert field_color_range("correlation", np.array([np.inf, np.nan])) is None


def test_a_field_of_zeros_still_has_a_range_the_boxes_can_show():
    low, high = field_color_range("exx", np.zeros((3, 3)))
    assert low == -high
    assert high >= 1e-5


def test_percentile_of_zero_falls_back_to_the_largest_value():
    values = np.zeros(1000)
    values[:5] = 0.2
    assert field_color_range("exx", values) == (-0.2, 0.2)


def test_sampled_frames_are_even_and_keep_both_ends():
    assert sample_positions(0, 100) == []
    assert sample_positions(3, 100) == [0, 1, 2]
    positions = sample_positions(1000, 100)
    assert len(positions) == 32
    assert positions[0] == 0 and positions[-1] == 999
    assert max(np.diff(positions)) - min(np.diff(positions)) <= 1


def test_large_frames_use_fewer_samples():
    assert len(sample_positions(1000, 1_000_000)) == 8


def test_series_reads_each_sampled_frame_once_and_stays_within_the_value_limit(monkeypatch):
    results = [make_result(shape=(300, 400)) for _ in range(5)] * 20
    reads = []
    sizes = []

    def read(result, key):
        reads.append(key)
        return getattr(result, key)

    real = color_range._frame_extent
    monkeypatch.setattr(color_range, "_frame_extent",
                        lambda key, values: sizes.append(values.size) or real(key, values))
    monkeypatch.setattr(color_range, "MAX_VALUES", 100_000)
    assert series_color_range("exx", results, read) is not None
    sampled = color_range.sample_positions(len(results), results[0].exx.size)
    assert len(sampled) == 8
    assert reads.count("exx") == len(sampled)
    assert reads.count("correlation") == reads.count("exx")
    assert sum(sizes) <= 100_000


def _read(result, key):
    return getattr(result, key)


def _lost_track():
    """A frame after the specimen is lost: one value everywhere, zero correlation."""
    result = make_result()
    result.displacements[...] = -50.0
    result.exx[:] = result.eyy[:] = result.exy[:] = 0.0
    result.correlation[:] = 0.0
    return result


def test_frames_of_a_lost_track_do_not_set_the_range():
    # A lost frame's median correlation is below the tracking limit, so it is
    # left out however wide its values reach.
    series = [make_result(scale) for scale in np.linspace(0.1, 1.0, 40)]
    series += [_lost_track() for _ in range(3)]
    assert series_color_range("u", series, _read) == (-12.0, 12.0)
    assert series_color_range("correlation", series, _read) == (0.7, 1.0)


def _peaked_series(peak_scale=5.0):
    """A long run that deforms most in its middle, then returns, tracked throughout."""
    series = [make_result(0.2) for _ in range(1000)]
    # About one tenth of the run, so a rule that ranks frames can drop all of it.
    for position in range(400, 500):
        series[position] = make_result(peak_scale)
    return series


def test_a_peak_in_the_middle_of_a_tracked_run_sets_the_range():
    assert series_color_range("v", _peaked_series(), _read) == (-15.0, 15.0)
    assert series_color_range("exx", _peaked_series(), _read) == (-0.5, 0.5)


def test_a_run_that_peaks_and_then_loses_the_specimen_keeps_the_peak():
    series = _peaked_series(2.0)
    series[950:] = [_lost_track() for _ in range(50)]
    assert series_color_range("u", series, _read) == (-25.0, 25.0)
    assert series_color_range("correlation", series, _read) == (0.7, 1.0)


def test_a_lost_track_that_only_ends_the_sample_is_left_out_too():
    series = [make_result() for _ in range(99)] + [_lost_track()]
    assert series_color_range("u", series, _read) == (-12.0, 12.0)


def _without_correlation(result):
    result.correlation[:] = np.nan
    return result


def test_without_correlation_values_only_a_small_share_of_frames_is_left_out():
    series = [_without_correlation(make_result()) for _ in range(99)]
    series.append(_without_correlation(make_result(5.0)))
    assert len(sample_positions(len(series), series[0].exx.size)) == 32
    # One wild frame of the 32 sampled is left out.
    assert series_color_range("u", series, _read) == (-12.0, 12.0)
    # Two are a peak, which stays.
    series[0] = _without_correlation(make_result(5.0))
    assert series_color_range("u", series, _read) == (-60.0, 60.0)


def test_a_short_run_without_correlation_values_leaves_out_nothing():
    series = [_without_correlation(make_result(scale)) for scale in (0.1, 1.0)]
    assert series_color_range("u", series, _read) == (-12.0, 12.0)


def test_a_run_of_low_correlation_is_still_read_from_its_values():
    series = [make_result() for _ in range(100)]
    for result in series:
        result.correlation[:] = 0.3
    assert series_color_range("u", series, _read) == (-12.0, 12.0)
    assert series_color_range("correlation", series, _read) == (0.3, 1.0)


def test_a_frame_with_no_correlation_array_counts_as_not_tracked():
    assert not color_range._frame_is_tracked(None, 100)
    assert not color_range._frame_is_tracked(np.full(5, np.nan), 100)
    assert not color_range._frame_is_tracked(np.full(5, 0.49), 100)
    assert color_range._frame_is_tracked(np.full(5, 0.5), 100)


def test_a_growing_field_keeps_the_range_of_its_last_frames():
    series = [make_result(scale) for scale in np.linspace(0.01, 1.0, 100)]
    assert series_color_range("exx", series, _read) == (-0.1, 0.1)


def test_a_short_series_uses_its_widest_frame():
    assert series_color_range("u", [make_result(0.1), make_result(1.0)], _read) == (-12.0, 12.0)


def test_a_long_narrow_frame_also_stays_within_the_value_limit():
    values = np.arange(1000.0).reshape(1, -1)
    assert color_range._thin(values, 100).size <= 100
    assert color_range._thin(values.ravel(), 100).size <= 100


def test_principal_angle_reads_nothing():
    def read(_result, _key):
        raise AssertionError("theta_p has a fixed range")
    assert series_color_range("theta_p", [make_result()], read) == (-90.0, 90.0)


def test_a_series_without_finite_values_gives_no_range():
    result = make_result()
    result.exx[:] = np.nan
    assert series_color_range("exx", [result], lambda r, key: getattr(r, key)) is None
    assert series_color_range("exx", [], lambda r, key: getattr(r, key)) is None


def test_each_field_has_its_own_range(main_window):
    install(main_window, [make_result(scale) for scale in (0.5, 1.0)])
    result = main_window._results[-1]
    ranges = {key:main_window._resolve_overlay_range(getattr(result, key), key)
              for key in ("exx", "eyy", "u", "v", "correlation", "theta_p")}
    assert ranges["exx"] == (-0.1, 0.1)
    assert ranges["eyy"] == (-0.02, 0.02)
    assert ranges["u"] == (-12.0, 12.0)
    assert ranges["v"] == (-3.0, 3.0)
    assert ranges["correlation"] == (0.7, 1.0)
    assert ranges["theta_p"] == (-90.0, 90.0)


def test_the_range_depends_on_the_field_asked_for_not_the_one_on_screen(main_window):
    install(main_window, [make_result()])
    select(main_window, "exx")
    main_window._spin_cbar_max.setValue(0.5)
    result = main_window._results[-1]
    assert main_window._resolve_overlay_range(result.exx, "exx")[1] == 0.5
    # A snapshot or a movie of another field keeps that field's range.
    assert main_window._resolve_overlay_range(result.u, "u") == (-12.0, 12.0)


def test_an_edit_changes_that_field_only_and_survives_switching(main_window):
    install(main_window, [make_result()])
    select(main_window, "exx")
    draw(main_window, "exx")
    assert boxes(main_window) == (-0.1, 0.1)

    main_window._spin_cbar_max.setValue(0.25)
    assert main_window._color_limit_overrides == {"exx": (-0.1, 0.25)}

    select(main_window, "eyy")
    draw(main_window, "eyy")
    assert boxes(main_window) == (-0.02, 0.02)
    assert main_window._color_limit_overrides == {"exx": (-0.1, 0.25)}

    select(main_window, "exx")
    draw(main_window, "exx")
    assert boxes(main_window) == (-0.1, 0.25)


def test_showing_a_range_is_not_an_edit(main_window):
    install(main_window, [make_result()])
    select(main_window, "u")
    draw(main_window, "u")
    assert boxes(main_window) == (-12.0, 12.0)
    assert main_window._color_limit_overrides == {}


def test_a_shown_range_leaves_text_being_typed_alone(main_window):
    install(main_window, [make_result()])
    select(main_window, "exx")
    main_window._spin_cbar_max.setValue(0.25)
    line = main_window._spin_cbar_max.lineEdit()
    line.setText("0.25")
    draw(main_window, "exx")
    assert line.text() == "0.25"


def test_ends_typed_across_each_other_draw_nothing_but_stay_shown(main_window):
    install(main_window, [make_result()])
    select(main_window, "exx")
    main_window._spin_cbar_min.setValue(0.5)
    main_window._spin_cbar_max.setValue(0.1)
    result = main_window._results[-1]
    assert main_window._resolve_overlay_range(result.exx, "exx") is None
    select(main_window, "eyy")
    draw(main_window, "eyy")
    select(main_window, "exx")
    draw(main_window, "exx")
    assert boxes(main_window) == (0.5, 0.1)


def saturated(window):
    text = window._lbl_stats.text()
    return "飽和" in text or "saturated" in text


def test_the_share_of_values_a_range_gives_up_is_not_saturation():
    values = np.linspace(-0.1, 0.1, 1000)
    assert not color_range.exceeds_data_range((-0.1, 0.1), values)
    values[:10] = 5.0
    assert not color_range.exceeds_data_range((-0.1, 0.1), values)
    values[10] = 5.0
    assert color_range.exceeds_data_range((-0.1, 0.1), values)
    # The two one-sided ranges follow the same rule.
    assert color_range.exceeds_data_range((0.0, 0.1), np.linspace(-0.1, 0.1, 1000))
    assert color_range.exceeds_data_range((0.8, 1.0), np.linspace(0.5, 1.0, 1000))


def test_saturation_of_a_range_from_the_results_ignores_a_few_wild_points(main_window):
    result = make_result(shape=(30, 40))
    result.exx[0, :5] = 5.0  # Under 1% of the frame.
    install(main_window, [result])
    select(main_window, "exx")
    draw(main_window, "exx")
    assert boxes(main_window) == (-0.1, 0.1)
    assert not saturated(main_window)


def test_saturation_is_reported_for_any_value_outside_an_edited_range(main_window):
    result = make_result(shape=(30, 40))
    result.exx[0, 0] = 5.0
    install(main_window, [result])
    select(main_window, "exx")
    draw(main_window, "exx")
    assert not saturated(main_window)
    main_window._spin_cbar_max.setValue(0.3)
    draw(main_window, "exx")
    assert saturated(main_window)


def test_saturation_is_reported_for_a_frame_the_range_does_not_cover(main_window):
    series = [make_result() for _ in range(99)]
    # Between the sampled frames, as a short peak or the start of a lost track is.
    unsampled = next(index for index in range(99)
                     if index not in sample_positions(99, series[0].exx.size))
    series[unsampled] = make_result(3.0)
    install(main_window, series)
    select(main_window, "exx")
    main_window._current_result = series[0]
    draw(main_window, "exx")
    assert not saturated(main_window)
    main_window._current_result = series[unsampled]
    draw(main_window, "exx")
    assert boxes(main_window) == (-0.1, 0.1)
    assert saturated(main_window)


def test_the_principal_angle_never_saturates_its_whole_range(main_window):
    install(main_window, [make_result()])
    select(main_window, "theta_p")
    window_range = main_window._resolve_overlay_range(main_window._results[-1].theta_p, "theta_p")
    assert window_range == (-90.0, 90.0)
    draw(main_window, "theta_p")
    assert not saturated(main_window)


def test_a_redraw_does_not_work_the_range_out_again(main_window, monkeypatch):
    install(main_window, [make_result() for _ in range(100)])
    reads = []
    real = display_cache_ui.component
    monkeypatch.setattr(display_cache_ui, "component",
                        lambda result, name: reads.append(name) or real(result, name))
    result = main_window._results[-1]
    first = main_window._resolve_overlay_range(result.exx, "exx")
    assert 0 < reads.count("exx") <= 32
    count = len(reads)
    for _ in range(5):
        assert main_window._resolve_overlay_range(result.exx, "exx") == first
    assert len(reads) == count


def test_a_growing_run_recomputes_only_after_a_quarter_more_results(main_window, monkeypatch):
    series = [make_result() for _ in range(8)]
    monkeypatch.setattr(main_window, "_active_results", lambda: series)
    calls = []
    real = color_range.series_color_range

    def counted(key, results, read):
        calls.append(len(results))
        return real(key, results, read)

    monkeypatch.setattr(color_range, "series_color_range", counted)
    data = series[0].exx
    main_window._resolve_overlay_range(data, "exx")
    series.append(make_result())
    series.append(make_result())
    main_window._resolve_overlay_range(data, "exx")
    assert calls == [8]
    series.append(make_result())
    main_window._resolve_overlay_range(data, "exx")
    assert calls == [8, 11]
    # The end of the run is a new generation.
    main_window._results_generation += 1
    main_window._resolve_overlay_range(data, "exx")
    assert calls == [8, 11, 11]


def test_new_results_replace_the_range(main_window):
    install(main_window, [make_result()])
    assert main_window._resolve_overlay_range(
        main_window._results[-1].exx, "exx") == (-0.1, 0.1)
    install(main_window, [make_result(10.0)])
    assert main_window._resolve_overlay_range(
        main_window._results[-1].exx, "exx") == (-1.0, 1.0)


def test_the_range_starts_no_conversion_of_a_series(main_window, monkeypatch):
    install(main_window, [make_result()])

    def refuse(*_args, **_kwargs):
        raise AssertionError("a color range must not convert a series")

    for name in ("_request_finite_strain_series_cache", "_start_corrected_results_worker"):
        monkeypatch.setattr(main_window, name, refuse)
    main_window._combo_strain_measure.blockSignals(True)
    main_window._combo_strain_measure.setCurrentIndex(1)
    main_window._combo_strain_measure.blockSignals(False)
    result = main_window._results[-1]
    assert main_window._resolve_overlay_range(result.exx, "exx") == (-0.1, 0.1)


def test_results_without_values_fall_back_to_the_frame_on_screen(main_window):
    result = make_result()
    result.correlation[:] = np.nan
    install(main_window, [result])
    # The series has nothing; the frame's own values are all there is.
    frame = np.linspace(0.5, 1.0, 101)
    assert main_window._resolve_overlay_range(frame, "correlation") == (0.5, 1.0)
    assert main_window._resolve_overlay_range(result.correlation, "correlation") is None


def test_without_results_the_frame_on_screen_gives_the_range(main_window):
    assert main_window._active_results() == []
    frame = np.linspace(-0.02, 0.02, 1000)
    assert main_window._resolve_overlay_range(frame, "exx") == (-0.02, 0.02)


def test_a_failed_read_leaves_the_frame_on_screen_to_set_the_range(main_window, monkeypatch):
    install(main_window, [make_result()])

    def fail(*_args):
        raise OSError("the results cannot be read")

    monkeypatch.setattr(display_cache_ui, "component", fail)
    frame = np.linspace(-0.02, 0.02, 1000)
    assert main_window._resolve_overlay_range(frame, "exx") == (-0.02, 0.02)


def test_the_bundled_sample_view_fixes_its_own_field_only(main_window):
    install(main_window, [make_result()])
    select(main_window, "exx")
    main_window._spin_cbar_max.setValue(0.25)
    select(main_window, "eyy")
    main_window._apply_bundled_sample_view()
    low, high = window_module.BUNDLED_SAMPLE_COLOR_RANGE
    assert main_window._color_limit_overrides == {"eyy": (low, high)}
    assert boxes(main_window) == (low, high)
    result = main_window._results[-1]
    assert main_window._resolve_overlay_range(result.eyy, "eyy") == (low, high)
    assert main_window._resolve_overlay_range(result.exx, "exx") == (-0.1, 0.1)


def test_a_range_typed_over_the_sample_is_the_user_s_and_stays(main_window):
    install(main_window, [make_result()])
    select(main_window, "eyy")
    main_window._apply_bundled_sample_view()
    main_window._spin_cbar_max.setValue(0.5)
    low = window_module.BUNDLED_SAMPLE_COLOR_RANGE[0]
    main_window._drop_bundled_sample_color_limits()
    assert main_window._color_limit_overrides == {"eyy": (low, 0.5)}


def test_dropping_the_sample_range_leaves_other_edits_alone(main_window):
    install(main_window, [make_result()])
    select(main_window, "eyy")
    main_window._apply_bundled_sample_view()
    main_window._color_limit_overrides["exx"] = window_module.BUNDLED_SAMPLE_COLOR_RANGE
    main_window._drop_bundled_sample_color_limits()
    assert main_window._color_limit_overrides == {
        "exx": window_module.BUNDLED_SAMPLE_COLOR_RANGE}
    # Nothing is left to drop a second time.
    main_window._drop_bundled_sample_color_limits()
    assert main_window._bundled_sample_color_field is None
