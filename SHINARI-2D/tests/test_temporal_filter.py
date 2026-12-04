"""Tests for temporal filtering of synthetic DIC result sequences.

Cases cover filter settings, bypasses, spike attenuation, noise variance,
frequency filtering, and linear detrending. Other checks cover preservation
of an input strain value, distinct pixel signals, displacement-based strain
reconstruction, and tracked coordinates.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.core.dic_engine import DICResult
from src.core.temporal_filter import (
    TemporalFilterParameters,
    apply_temporal_filter,
    apply_to_1d_series,
)


# ----------------------------------------------------------
# Test helpers
# ----------------------------------------------------------

def _make_result(exx: np.ndarray, eyy: np.ndarray, exy: np.ndarray) -> DICResult:
    """Build a minimal DICResult from exx/eyy/exy."""
    rows, cols = exx.shape
    disp = np.zeros((rows, cols, 2), dtype=np.float64)
    grid_x = np.arange(cols, dtype=np.float64).reshape(1, -1).repeat(rows, axis=0)
    grid_y = np.arange(rows, dtype=np.float64).reshape(-1, 1).repeat(cols, axis=1)
    return DICResult(
        displacements=disp,
        correlation=np.ones((rows, cols), dtype=np.float64),
        exx=exx.astype(np.float64),
        eyy=eyy.astype(np.float64),
        exy=exy.astype(np.float64),
        grid_x=grid_x,
        grid_y=grid_y,
        backend="test",
    )


def _make_timeseries_volume(
    n_frames: int = 50, rows: int = 4, cols: int = 4,
    base_signal: np.ndarray | None = None,
) -> list[DICResult]:
    """Generate n_frames DICResult objects, each of shape (rows, cols).

    Each strain field has the same series at all pixels; None selects zeros.
    """
    if base_signal is None:
        base_signal = np.zeros(n_frames)
    out = []
    for t in range(n_frames):
        val = float(base_signal[t])
        exx = np.full((rows, cols), val)
        eyy = np.full((rows, cols), val * 0.5)
        exy = np.full((rows, cols), val * 0.1)
        out.append(_make_result(exx, eyy, exy))
    return out




def _ramp_results(n_frames, dc=0.0, rows=5, cols=5):
    """Accumulated translation with fixed spatial displacement gradients."""
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    results = []
    for t in range(n_frames):
        u = 0.10 * xx
        v = 0.05 * yy + 0.2 * t + dc
        results.append(DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=np.ones((rows, cols)),
            exx=np.zeros((rows, cols)), eyy=np.zeros((rows, cols)),
            exy=np.zeros((rows, cols)),
            grid_x=xx + u, grid_y=yy + v, backend="test-ramp",
        ))
    return results


_CONSISTENT = dict(recompute_strain_from_displacement=True, step_size=1.0)


# ----------------------------------------------------------
# Parameter behavior
# ----------------------------------------------------------

class TestTemporalFilterParameters:
    def test_default_all_off(self):
        p = TemporalFilterParameters()
        assert p.enabled is False
        assert p.has_active_filter() is False

    def test_has_active_filter_detects_each(self):
        for field in ["detrend_on", "hampel_on", "median_on",
                      "moving_avg_on", "highpass_on", "lowpass_on"]:
            p = TemporalFilterParameters(enabled=True, **{field: True})
            assert p.has_active_filter() is True, f"{field} not detected"

    def test_cache_key_changes_on_param_change(self):
        p1 = TemporalFilterParameters(enabled=True, lowpass_on=True, lowpass_hz=50.0)
        p2 = TemporalFilterParameters(enabled=True, lowpass_on=True, lowpass_hz=10.0)
        assert p1.cache_key() != p2.cache_key()

    def test_cache_key_stable(self):
        p1 = TemporalFilterParameters(enabled=True, median_on=True, median_window=5)
        p2 = TemporalFilterParameters(enabled=True, median_on=True, median_window=5)
        assert p1.cache_key() == p2.cache_key()


# ----------------------------------------------------------
# Bypass cases
# ----------------------------------------------------------

class TestBypass:
    def test_empty_results_returned_as_is(self):
        out = apply_temporal_filter([], TemporalFilterParameters(enabled=True))
        assert out == []

    def test_disabled_returns_input(self):
        results = _make_timeseries_volume(n_frames=20)
        params = TemporalFilterParameters(enabled=False, median_on=True)
        out = apply_temporal_filter(results, params, fps=100.0)
        # enabled=False, so it passes through unchanged (same object)
        assert out is results

    def test_no_active_filter_returns_input(self):
        results = _make_timeseries_volume(n_frames=20)
        params = TemporalFilterParameters(enabled=True)  # all OFF
        out = apply_temporal_filter(results, params, fps=100.0)
        assert out is results

    def test_too_few_frames_returns_input(self):
        results = _make_timeseries_volume(n_frames=2)
        params = TemporalFilterParameters(enabled=True, median_on=True)
        out = apply_temporal_filter(results, params, fps=100.0)
        assert out is results


# ----------------------------------------------------------
# Individual filter behavior
# ----------------------------------------------------------

class TestMedianFilter:
    def test_removes_isolated_spike(self):
        """Insert a huge spike on a single frame and check the median filter removes it."""
        n = 30
        signal = np.zeros(n)
        signal[15] = 1000.0  # single-point spike
        results = _make_timeseries_volume(n_frames=n, base_signal=signal)
        params = TemporalFilterParameters(
            enabled=True, median_on=True, median_window=5,
        )
        out = apply_temporal_filter(results, params, fps=100.0)
        # The exx value on the spike frame (i=15) is heavily attenuated
        assert abs(out[15].exx[0, 0]) < 1.0, \
            f"Spike not removed: {out[15].exx[0, 0]}"


class TestHampelFilter:
    def test_removes_outlier(self):
        """One outlier among normal values -- check the Hampel filter replaces it."""
        n = 30
        signal = 0.01 * np.sin(np.arange(n) * 0.5)
        signal[10] = 100.0  # gross outlier
        results = _make_timeseries_volume(n_frames=n, base_signal=signal)
        params = TemporalFilterParameters(
            enabled=True, hampel_on=True, hampel_window=7, hampel_n_sigma=3.0,
        )
        out = apply_temporal_filter(results, params, fps=100.0)
        # The outlier has been removed
        assert abs(out[10].exx[0, 0]) < 1.0


@pytest.mark.parametrize("filter_name", ["hampel", "median"])
def test_short_three_frame_series_shrinks_filter_window(filter_name):
    """A configured window longer than T must still process a valid 3-frame series."""
    signal = np.array([0.0, 100.0, 0.0])
    results = _make_timeseries_volume(n_frames=3, base_signal=signal)
    kwargs = (
        {"hampel_on": True, "hampel_window": 7}
        if filter_name == "hampel"
        else {"median_on": True, "median_window": 5}
    )
    params = TemporalFilterParameters(enabled=True, **kwargs)

    out = apply_temporal_filter(results, params, fps=100.0)

    assert out is not results
    assert out[1].exx[0, 0] == pytest.approx(0.0)


@pytest.mark.parametrize("filter_name", ["hampel", "median"])
def test_two_frames_return_input_for_hampel_and_median(filter_name):
    results = _make_timeseries_volume(
        n_frames=2, base_signal=np.array([0.0, 100.0]),
    )
    kwargs = (
        {"hampel_on": True, "hampel_window": 7}
        if filter_name == "hampel"
        else {"median_on": True, "median_window": 5}
    )
    out = apply_temporal_filter(
        results, TemporalFilterParameters(enabled=True, **kwargs), fps=100.0,
    )

    assert out is results


class TestMovingAverage:
    def test_smooths_noise(self):
        """Apply a moving average to white noise and check the variance drops."""
        rng = np.random.default_rng(42)
        n = 100
        signal = rng.normal(0, 1, n)
        results = _make_timeseries_volume(n_frames=n, base_signal=signal)
        params = TemporalFilterParameters(
            enabled=True, moving_avg_on=True, moving_avg_window=10,
        )
        out = apply_temporal_filter(results, params, fps=100.0)
        in_var = np.var([r.exx[0, 0] for r in results])
        out_var = np.var([r.exx[0, 0] for r in out])
        assert out_var < in_var * 0.5  # variance clearly drops after moving-average filtering


class TestLowpass:
    def test_attenuates_high_freq(self):
        """Apply a lowpass filter to a high-frequency signal -- expect strong attenuation."""
        n = 200
        fs = 1000.0
        t = np.arange(n) / fs
        # a 200 Hz sine wave
        signal = np.sin(2 * np.pi * 200 * t)
        results = _make_timeseries_volume(n_frames=n, base_signal=signal)
        params = TemporalFilterParameters(
            enabled=True, lowpass_on=True, lowpass_hz=10.0,
        )
        out = apply_temporal_filter(results, params, fps=fs)
        out_amp = np.max(np.abs([r.exx[0, 0] for r in out]))
        assert out_amp < 0.1, f"Lowpass did not attenuate: amp={out_amp}"

    def test_low_frequency_peak_amplitude_exceeds_threshold(self):
        """Check that the filtered 2 Hz signal has peak absolute amplitude above 0.8."""
        n = 200
        fs = 1000.0
        t = np.arange(n) / fs
        signal = np.sin(2 * np.pi * 2 * t)  # 2 Hz
        results = _make_timeseries_volume(n_frames=n, base_signal=signal)
        params = TemporalFilterParameters(
            enabled=True, lowpass_on=True, lowpass_hz=20.0,
        )
        out = apply_temporal_filter(results, params, fps=fs)
        out_amp = np.max(np.abs([r.exx[0, 0] for r in out]))
        assert out_amp > 0.8, f"Lowpass attenuated low freq: amp={out_amp}"


class TestHighpass:
    def test_removes_dc_offset(self):
        """Apply a highpass filter to a signal with a DC offset -- expect the mean to drop to near 0."""
        n = 200
        fs = 1000.0
        signal = np.full(n, 5.0) + 0.1 * np.sin(2 * np.pi * 50 * np.arange(n) / fs)
        results = _make_timeseries_volume(n_frames=n, base_signal=signal)
        params = TemporalFilterParameters(
            enabled=True, highpass_on=True, highpass_hz=10.0,
        )
        out = apply_temporal_filter(results, params, fps=fs)
        ts = np.array([r.exx[0, 0] for r in out])
        assert abs(np.mean(ts)) < 0.5  # the DC offset of 5.0 has been removed


class TestDetrend:
    def test_removes_linear_trend(self):
        """A linear-trend signal is removed by detrend."""
        n = 100
        signal = np.arange(n).astype(float)  # 0..99 linear
        results = _make_timeseries_volume(n_frames=n, base_signal=signal)
        params = TemporalFilterParameters(enabled=True, detrend_on=True)
        out = apply_temporal_filter(results, params, fps=100.0)
        ts = np.array([r.exx[0, 0] for r in out])
        # after trend removal the mean is near 0
        assert abs(np.mean(ts)) < 0.01
        # amplitude also drops substantially
        assert np.std(ts) < 0.01


# ----------------------------------------------------------
# Input strain-value preservation
# ----------------------------------------------------------

class TestInputValuePreservation:
    def test_input_spike_value_is_preserved(self):
        n = 30
        signal = np.zeros(n)
        signal[15] = 100.0
        results = _make_timeseries_volume(n_frames=n, base_signal=signal)
        original_value = float(results[15].exx[0, 0])
        params = TemporalFilterParameters(
            enabled=True, median_on=True, median_window=5,
        )
        _ = apply_temporal_filter(results, params, fps=100.0)
        # The sampled input spike value is unchanged.
        assert results[15].exx[0, 0] == original_value


# ----------------------------------------------------------
# Distinct constant and sinusoidal pixel signals
# ----------------------------------------------------------

class TestDistinctPixelSignals:
    def test_constant_and_sinusoidal_pixels_remain_distinct(self):
        """Check that a constant pixel stays constant while a sine-wave pixel varies."""
        n = 60
        rows, cols = 1, 2
        results = []
        for t in range(n):
            exx = np.array([[np.sin(2 * np.pi * t / 10), 1.0]])
            eyy = np.zeros((rows, cols))
            exy = np.zeros((rows, cols))
            results.append(_make_result(exx, eyy, exy))
        params = TemporalFilterParameters(
            enabled=True, moving_avg_on=True, moving_avg_window=3,
        )
        out = apply_temporal_filter(results, params, fps=100.0)
        # pixel (0,1) is constant, so it stays constant
        constant_ts = np.array([r.exx[0, 1] for r in out])
        assert np.allclose(constant_ts, 1.0, atol=0.01)
        # pixel (0,0) is a sine wave, so it varies
        sin_ts = np.array([r.exx[0, 0] for r in out])
        assert np.std(sin_ts) > 0.1


# ----------------------------------------------------------
# Displacement-based strain reconstruction
# ----------------------------------------------------------

class TestDisplacementConsistentMode:
    """Mode that time-filters displacement, then recomputes strain and tracked
    position from that filtered displacement."""

    def _disp_results(self, n_frames, rows=5, cols=5, seed=None):
        yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
        rng = np.random.RandomState(seed) if seed is not None else None
        out = []
        for t in range(n_frames):
            u = 0.10 * xx
            v = 0.05 * yy + 0.2 * t        # dv/dy=0.05; +0.2t is uniform translation over time.
            if rng is not None:
                u = u + rng.normal(0, 0.02, (rows, cols))
                v = v + rng.normal(0, 0.02, (rows, cols))
            out.append(DICResult(
                displacements=np.stack([u, v], axis=-1),
                correlation=np.ones((rows, cols)),
                exx=np.zeros((rows, cols)), eyy=np.zeros((rows, cols)),
                exy=np.zeros((rows, cols)),
                grid_x=(xx + u), grid_y=(yy + v), backend="t",
            ))
        return out

    def test_strain_recomputed_from_displacement(self):
        res = self._disp_results(20)
        p = TemporalFilterParameters(enabled=True, moving_avg_on=True,
                                     moving_avg_window=3)
        out = apply_temporal_filter(
            res, p, fps=100.0, recompute_strain_from_displacement=True,
            step_size=1.0, displacement_smoothing_sigma=0.0,
        )
        mid = out[10]
        # at the center cell, eyy=dv/dy=0.05 and exx=du/dx=0.10 are reproduced
        assert abs(float(mid.eyy[2, 2]) - 0.05) < 1e-3
        assert abs(float(mid.exx[2, 2]) - 0.10) < 1e-3
        assert "+tfilter(disp)" in mid.backend

    def test_detrend_does_not_touch_displacement(self):
        """Consistent strain reconstruction preserves accumulated displacement."""
        res = _ramp_results(30)
        assert abs(float(res[-1].displacements[..., 1].mean()) - 5.9) < 1e-12
        p = TemporalFilterParameters(enabled=True, detrend_on=True)
        out = apply_temporal_filter(res, p, fps=100.0, **_CONSISTENT)
        assert out is res
        assert abs(float(out[-1].displacements[..., 1].mean()) - 5.9) < 1e-12

    def test_default_mode_attenuates_strain_spike(self):
        """Check strain-spike attenuation with the default reconstruction setting."""
        n = 40
        sig = np.zeros(n)
        sig[20] = 10.0  # spike
        res = _make_timeseries_volume(n, base_signal=sig)
        p = TemporalFilterParameters(enabled=True, median_on=True,
                                     median_window=5)
        out = apply_temporal_filter(res, p, fps=100.0)  # default mode
        # The strain spike is attenuated in the default mode.
        assert abs(out[20].exx[0, 0]) < 1.0

    def test_grid_follows_filtered_displacement(self):
        """Check that Hampel-style filtering reduces the sampled tracked-coordinate jump."""
        rng = np.random.RandomState(0)
        rows = cols = 5
        T = 30
        yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
        res = []
        for t in range(T):
            u = 0.1 * xx + rng.normal(0, 0.02, (rows, cols))
            v = 0.05 * yy + 0.2 * t + rng.normal(0, 0.02, (rows, cols))
            if t == 15:
                v[0, 2] += 8.0          # a jump on a single frame
            res.append(DICResult(
                displacements=np.stack([u, v], axis=-1),
                correlation=np.ones((rows, cols)),
                exx=np.zeros((rows, cols)), eyy=np.zeros((rows, cols)),
                exy=np.zeros((rows, cols)),
                grid_x=(xx + u), grid_y=(yy + v), backend="t",
            ))
        p = TemporalFilterParameters(enabled=True, hampel_on=True,
                                     hampel_window=7, hampel_n_sigma=3.0)
        out = apply_temporal_filter(
            res, p, fps=100.0, recompute_strain_from_displacement=True,
            step_size=1.0, displacement_smoothing_sigma=1.0,
        )
        assert float(res[15].grid_y[0, 2]) > 9.0    # raw data has the jump
        assert float(out[15].grid_y[0, 2]) < 6.0    # after filtering it is back


class TestProtectedStages:
    def test_highpass_does_not_touch_displacement_in_consistency_mode(self):
        res = _ramp_results(200, dc=20.0)
        p = TemporalFilterParameters(
            enabled=True, highpass_on=True, highpass_hz=10.0)
        out = apply_temporal_filter(res, p, fps=1000.0, **_CONSISTENT)
        assert out is res
        input_mean = np.mean([r.displacements[..., 1] for r in res])
        output_mean = np.mean([r.displacements[..., 1] for r in out])
        assert abs(output_mean - input_mean) < 1e-12

    def test_consistency_mode_still_applies_the_other_stages(self):
        res = _ramp_results(30)
        p = TemporalFilterParameters(
            enabled=True, detrend_on=True,
            moving_avg_on=True, moving_avg_window=3)
        out = apply_temporal_filter(res, p, fps=100.0, **_CONSISTENT)
        assert out is not res
        assert abs(float(out[-1].displacements[..., 1].mean())
                   - 5.833333333333333) < 1e-9

    def test_old_preset_flags_give_the_same_displacement_as_flags_off(self):
        res = _ramp_results(40)
        filters = dict(enabled=True, moving_avg_on=True, moving_avg_window=3,
                       lowpass_on=True, lowpass_hz=20.0)
        p_on = TemporalFilterParameters(
            **filters, detrend_on=True, highpass_on=True)
        p_off = TemporalFilterParameters(
            **filters, detrend_on=False, highpass_on=False)
        out_on = apply_temporal_filter(res, p_on, fps=100.0, **_CONSISTENT)
        out_off = apply_temporal_filter(res, p_off, fps=100.0, **_CONSISTENT)
        for first, second in zip(out_on, out_off):
            for field in ("displacements", "exx", "eyy", "exy", "grid_x", "grid_y"):
                assert np.array_equal(getattr(first, field), getattr(second, field))

    @pytest.mark.parametrize("protected", [
        {"detrend_on": True},
        {"highpass_on": True, "highpass_hz": 5.0},
        {"detrend_on": True, "highpass_on": True, "highpass_hz": 5.0},
    ])
    def test_protected_stages_only_returns_the_input_list(self, protected):
        res = _ramp_results(20)
        p = TemporalFilterParameters(enabled=True, **protected)
        assert apply_temporal_filter(res, p, fps=100.0, **_CONSISTENT) is res

    def test_protection_warning_is_logged_once(self, caplog):
        p = TemporalFilterParameters(
            enabled=True, detrend_on=True, highpass_on=True, moving_avg_on=True)
        with caplog.at_level("WARNING", logger="src.core.temporal_filter"):
            apply_temporal_filter(_ramp_results(20), p, fps=100.0, **_CONSISTENT)
        records = [r for r in caplog.records
                   if r.name == "src.core.temporal_filter"
                   and "Detrend/Highpass は変位に適用しません" in r.getMessage()]
        assert len(records) == 1

    def test_no_protection_warning_when_the_two_stages_are_off(self, caplog):
        p = TemporalFilterParameters(enabled=True, moving_avg_on=True)
        with caplog.at_level("WARNING", logger="src.core.temporal_filter"):
            apply_temporal_filter(_ramp_results(20), p, fps=100.0, **_CONSISTENT)
        assert not [r for r in caplog.records
                    if r.name == "src.core.temporal_filter"
                    and "Detrend/Highpass は変位に適用しません" in r.getMessage()]

    def test_independent_mode_still_applies_detrend_and_highpass(self):
        detrended = apply_temporal_filter(
            _ramp_results(30),
            TemporalFilterParameters(enabled=True, detrend_on=True), fps=100.0)
        assert abs(float(detrended[-1].displacements[..., 1].mean())) < 1e-10
        highpassed = apply_temporal_filter(
            _ramp_results(200, dc=20.0),
            TemporalFilterParameters(
                enabled=True, highpass_on=True, highpass_hz=10.0), fps=1000.0)
        assert abs(float(np.mean(
            [r.displacements[..., 1] for r in highpassed]))) < 0.5

    def test_frequency_warning_does_not_count_the_protected_highpass(self, caplog):
        p = TemporalFilterParameters(
            enabled=True, highpass_on=True, moving_avg_on=True)
        with caplog.at_level("WARNING", logger="src.core.temporal_filter"):
            apply_temporal_filter(_ramp_results(20), p, fps=None, **_CONSISTENT)
        assert not [r for r in caplog.records
                    if r.name == "src.core.temporal_filter"
                    and "fps 未指定" in r.getMessage()]


class TestApplyTo1dSeriesGuard:
    def test_guard_dc_true_skips_detrend_and_highpass(self):
        series = np.arange(100, dtype=np.float64)
        p = TemporalFilterParameters(enabled=True, detrend_on=True, highpass_on=True)
        out = apply_to_1d_series(series, p, fps=100.0, guard_dc=True)
        np.testing.assert_array_equal(out, series)

    def test_default_keeps_the_previous_behavior(self):
        series = np.arange(100, dtype=np.float64)
        p = TemporalFilterParameters(enabled=True, detrend_on=True)
        out = apply_to_1d_series(series, p, fps=100.0)
        assert abs(float(out.mean())) < 0.01

    def test_preview_matches_the_full_application_for_protected_stages(self):
        res = _ramp_results(40, dc=3.0)
        p = TemporalFilterParameters(
            enabled=True, detrend_on=True, highpass_on=True, highpass_hz=5.0,
            moving_avg_on=True, moving_avg_window=3)
        series = np.array([r.displacements[2, 3, 1] for r in res])
        preview = apply_to_1d_series(series, p, 100.0, guard_dc=True)
        full = apply_temporal_filter(res, p, fps=100.0, **_CONSISTENT)
        expected = np.array([r.displacements[2, 3, 1] for r in full])
        assert np.max(np.abs(preview - expected)) < 1e-12
