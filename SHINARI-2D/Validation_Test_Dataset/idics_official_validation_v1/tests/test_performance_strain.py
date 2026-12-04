"""Contracts for the separate strain performance profile."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_performance_strain as perf


def test_line_scores_match_zero_based_reference_and_keep_invalid_points():
    star = perf.STARS[6]
    x = np.arange(15, star.width_px - 15)
    period = perf.period_from_paper_x(x + 1, width_px=star.width_px, period_max_px=star.period_max_px)
    expected = 80.
    signal = star.cutoff_amplitude + 0.0001 * (period - expected)
    u, v, corr = np.zeros_like(signal), np.zeros_like(signal), np.ones_like(signal)
    u[3], v[7], corr[9] = np.nan, np.nan, 0.49
    spatial = perf._line_metrics(star, perf.PAIR_SPATIAL, x, signal, u, v, corr)
    assert spatial["l10_px"] == pytest.approx(expected, abs=1e-8)
    assert (spatial["valid_points"], spatial["invalid_points"]) == (len(x) - 3, 3)
    noise = perf._line_metrics(star, perf.PAIR_NOISE, x, signal, u, v, corr)
    assert noise["noise_sd"] == pytest.approx(np.std(np.delete(signal, [3, 7, 9]), ddof=1))
    missing = perf._line_metrics(star, perf.PAIR_SPATIAL, x, np.full_like(signal, np.nan), u, v, corr)
    assert missing["status"] == "insufficient_valid_points"
    low = perf._line_metrics(star, perf.PAIR_SPATIAL, x, signal * 0.01, u, v, corr)
    assert low["status"] == "right_censored"
    assert "l10_px" not in low


def test_three_lowest_are_chosen_separately_and_partial_series_has_no_score():
    rows = [{"subset_px": size, "scores": {"figure13_noise_times_l10_squared": i + 1,
                                            "eq3_noise_squared_times_l10": 6 - i}}
            for i, size in enumerate(perf.SUBSET_SIZES)]
    results = perf._summarize(rows)
    assert results["figure13_noise_times_l10_squared"] == {"value": 2., "subsets_px": [9, 19, 29]}
    assert results["eq3_noise_squared_times_l10"] == {"value": 2., "subsets_px": [59, 49, 39]}
    assert perf._summarize(rows[:3]) == {}
    assert perf._summarize([{"subset_px": size, "pairs": {}} for size in perf.SUBSET_SIZES]) == {}


@pytest.mark.parametrize("backend", ["gpu", "cpu"])
@pytest.mark.parametrize(("profile", "weight"), [("balanced", 2500.), ("short-period", 600.)])
def test_measures_returned_strain_and_reads_back_center_coordinates(monkeypatch, backend, profile, weight):
    # Narrow synthetic strip; exercise the full measurement request without a CUDA dependency.
    monkeypatch.setattr(perf, "BAND_ROWS", 7)
    monkeypatch.setattr(perf, "STRAIN_WINDOW", 1)
    star = perf.STARS[6]
    job = perf.runner._planned_jobs_with_workers((6,), (19,), "grid5", 1)[0]
    x = np.arange(25, 75)
    job["evaluation_support"] = {"evaluated_first_x_px": int(x[0]), "evaluated_last_x_px": int(x[-1]),
                                 "preanalysis_image_edge_excluded_point_count_per_pair": 3932}
    y = np.full((7, len(x)), star.height_px // 2)
    values = np.zeros_like(y, dtype=float)
    result = SimpleNamespace(eyy=values, u=values, v=values, correlation=np.ones_like(values),
                             ref_x=np.tile(x, (7, 1)), ref_y=y, strain_from_affine=False)
    record = {"actual_backend": backend, "cpu_fallback": False, "provider_record":
              {"last_actual_device": "cuda:0", "icgn": {"actual_device": "cuda:0"}}}
    def execute(params, ref, roi, frames, n):
        assert params.strain_source == "grid"
        assert params.strain_window == 1 and params.disp_reg_lambda == weight
        assert params.extra["gpu_execution"]["mode"] == ("required" if backend == "gpu" else "cpu")
        assert roi == (0, star.height_px // 2 - 3 - 9, star.width_px, 25)
        assert len(list(frames())) == n == 1
        return SimpleNamespace(results=[result], execution_meta=record)
    monkeypatch.setattr(perf, "execute_frame_sequence", execute)
    images = {key: values for key in ("reference", perf.PAIR_SPATIAL, perf.PAIR_NOISE)}
    report = perf._measure(star, job, images, backend, perf.PROFILES[profile])
    assert report["settings"]["disp_reg_lambda"] == weight
    assert report["pairs"][perf.PAIR_SPATIAL]["status"] == "right_censored"
    assert report["pairs"][perf.PAIR_NOISE]["actual_backend"] == backend
    assert report["pairs"][perf.PAIR_NOISE]["valid_points"] == len(x)
    result.ref_y[3] += 1
    with pytest.raises(ValueError, match="coordinates"):
        perf._measure(star, job, images, backend, perf.PROFILES[profile])


@pytest.mark.parametrize(("args", "profile", "weight"), [
    ([], "balanced", 2500.),
    (["--profile", "short-period"], "short-period", 600.),
])
def test_run_keeps_input_failure_and_does_not_replace_an_earlier_result(tmp_path, args, profile, weight):
    output = tmp_path / "run.json"
    cli = ["--asset-root", str(tmp_path), "--output", str(output), "--stars", "3", "--subsets", "9", *args]
    with pytest.raises(FileNotFoundError):
        perf.main(cli)
    first = output.read_bytes()
    record = json.loads(first)
    assert record["status"] == "failed" and record["active"] == {"star": 3}
    assert (record["profile"], record["disp_reg_lambda"]) == (profile, weight)
    with pytest.raises(FileExistsError):
        perf.main(cli)
    assert output.read_bytes() == first
