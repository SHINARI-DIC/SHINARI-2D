"""Measure the central-line Green–Lagrange strain on DIC Challenge 2 Stars 3, 4 and 6.

The noise and resolution scores follow Reu et al., Experimental Mechanics,
https://doi.org/10.1007/s11340-021-00806-6. Lower scores are better.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from numpy.polynomial import Polynomial

import run_challenge2 as runner
from challenge2_definition import (
    PAIR_NOISE, PAIR_SPATIAL, POLYNOMIAL_DEGREE, STARS, SUBSET_SIZES, ZNCC_MIN_INCLUSIVE,
    default_asset_root,
)
from score_challenge2 import NoUpwardCrossing, first_upward_crossing, period_from_paper_x
from src.core.gpu_execution import execute_frame_sequence
from src.version import __version__
from verify_assets import load_catalog, sha256_file

STRAIN_STARS = (3, 4, 6)
BAND_ROWS = 151
STRAIN_WINDOW = 1
PROFILES = {"balanced": 2500.0, "short-period": 600.0}


def _load_images(star, asset_root, catalog):
    asset = next(item for item in catalog["assets"] if item["set_id"] == star.set_id)
    archive = asset_root / star.archive_relative_path
    if (asset["relative_archive_path"] != star.archive_relative_path
            or archive.stat().st_size != asset["archive_bytes"]
            or sha256_file(archive) != asset["archive_sha256"]):
        raise ValueError(f"Official Star {star.star} archive differs from the source catalog")
    members = {"reference": star.reference_member, PAIR_SPATIAL: star.deformed_member}
    if star.noisy:
        members[PAIR_NOISE] = star.noise_member
    images = {}
    for role, member in members.items():
        images[role], _ = runner.load_official_image(archive, asset, member, star.expected_shape)
    return images, asset["archive_sha256"]


def _line_metrics(star, pair, x, y, u, v, correlation):
    valid = (np.isfinite(y) & np.isfinite(u) & np.isfinite(v)
             & np.isfinite(correlation) & (correlation >= ZNCC_MIN_INCLUSIVE))
    values = np.asarray(y[valid], dtype=np.float64)
    counts = {"product_points": int(valid.size), "valid_points": int(values.size),
              "invalid_points": int(valid.size - values.size)}
    if values.size < (2 if pair == PAIR_NOISE else POLYNOMIAL_DEGREE + 1):
        return {**counts, "status": "insufficient_valid_points"}
    if pair == PAIR_NOISE:
        return {**counts, "status": "measured", "noise_sd": float(np.std(values, ddof=1))}

    periods = period_from_paper_x(x[valid] + 1, width_px=star.width_px,
                                  period_max_px=star.period_max_px)
    fit = Polynomial.fit(periods, values, deg=POLYNOMIAL_DEGREE)
    lower, upper = float(periods.min()), float(periods.max())
    counts["gross_errors"] = int(np.count_nonzero(np.abs(values) > 2 * star.true_amplitude))
    try:
        cutoff = first_upward_crossing(fit, threshold=star.cutoff_amplitude, lower=lower, upper=upper)
    except NoUpwardCrossing:
        response = fit(np.linspace(lower, upper, 200_001))
        if np.all(response < star.cutoff_amplitude):
            return {**counts, "status": "right_censored", "l10_lower_bound_px": upper}
        if np.all(response >= star.cutoff_amplitude):
            return {**counts, "status": "left_censored", "l10_upper_bound_px": lower}
        return {**counts, "status": "no_upward_crossing"}
    return {**counts, "status": "measured", "l10_px": float(cutoff)}


def _measure(star, job, images, backend, regularization):
    size = job["subset_size"]
    half = BAND_ROWS // 2
    roi = (0, star.height_px // 2 - half - size // 2, star.width_px, size + BAND_ROWS - 1)
    settings = dict(job["settings"], strain_window=STRAIN_WINDOW,
                    disp_reg_lambda=regularization, nmt_enabled=False)
    settings.pop("strain_profile")  # The horizontal probe uses a different number of rows.
    params = runner._dic_parameters(settings)
    params.extra["gpu_execution"] = {"schema_version": 1, "mode": "required" if backend == "gpu" else "cpu"}
    settings.pop("use_gpu")  # The product selects its device from the execution policy below.
    settings["gpu_execution"] = params.extra["gpu_execution"]
    settings["fixed_reference_carryover"] = params.fixed_reference_carryover
    support = job["evaluation_support"]
    x = np.arange(support["evaluated_first_x_px"], support["evaluated_last_x_px"] + 1)
    record = {"subset_px": size, "nominal_points_per_pair": job["planned_point_count_per_pair"],
              "excluded_edge_points_per_pair": support["preanalysis_image_edge_excluded_point_count_per_pair"],
              "center_x_range_px": [int(x[0]), int(x[-1])], "roi_xywh": list(roi),
              "settings": settings, "pairs": {}}
    for pair in star.pairs:
        outcome = execute_frame_sequence(params, images["reference"], roi,
                                         lambda: iter((images[pair],)), 1)
        execution = outcome.execution_meta
        if (execution["actual_backend"] != backend or execution["cpu_fallback"]
                or len(outcome.results) != 1):
            raise RuntimeError(f"Star {star.star}, subset {size}, {pair}: incomplete {backend} analysis")
        result = outcome.results[0]
        if result.strain_from_affine or result.eyy.shape != (BAND_ROWS, x.size):
            raise ValueError("The product did not return strain on the requested grid")
        measured = np.isfinite(result.u[half]) & np.isfinite(result.v[half])
        if (not np.allclose(result.ref_x[half, measured], x[measured], atol=0.001, rtol=0.0)
                or not np.allclose(result.ref_y[half, measured], star.height_px // 2, atol=0.001, rtol=0.0)):
            raise ValueError("The measured strain or its reference coordinates differ from the planned grid")
        row = _line_metrics(star, pair, x, result.eyy[half], result.u[half],
                            result.v[half], result.correlation[half])
        row["valid_fraction_of_nominal"] = row["valid_points"] / record["nominal_points_per_pair"]
        row["actual_backend"] = execution["actual_backend"]
        if backend == "gpu":
            provider = execution["provider_record"]
            row["device"] = provider["last_actual_device"]
            row["icgn_device"] = provider["icgn"]["actual_device"]
            if not all(str(row[key]).startswith("cuda:") for key in ("device", "icgn_device")):
                raise RuntimeError("The GPU did not execute the requested correlation and IC-GN")
        record["pairs"][pair] = row
    cut = record["pairs"][PAIR_SPATIAL].get("l10_px")
    noise = record["pairs"].get(PAIR_NOISE, {}).get("noise_sd")
    if cut is not None and noise is not None:
        record["scores"] = {"figure13_noise_times_l10_squared": noise * cut**2,
                            "eq3_noise_squared_times_l10": noise**2 * cut}
    return record


def _summarize(jobs):
    """Take the three lowest *separately* for each measure once all six sizes ran."""
    if {item["subset_px"] for item in jobs} != set(SUBSET_SIZES):
        return {}
    estimates = [item for item in jobs if "scores" in item]
    if len(estimates) < 3:
        return {}
    metrics = {}
    for name in estimates[0]["scores"]:
        best = sorted(estimates, key=lambda row: row["scores"][name])[:3]
        metrics[name] = {"value": float(np.mean([r["scores"][name] for r in best])),
                         "subsets_px": [r["subset_px"] for r in best]}
    return metrics


def _checkpoint(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                     suffix=".json", delete=False) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        temp = Path(stream.name)
    os.replace(temp, path)


def run(asset_root, output, stars, sizes, backend, workers, profile="balanced"):
    regularization = PROFILES[profile]
    jobs = runner._planned_jobs_with_workers(tuple(stars), tuple(sizes), "grid5", workers)
    catalog = load_catalog(runner.HERE / "source_catalog.json")
    report = {"product_version": __version__, "runner_sha256": sha256_file(Path(__file__)),
              "backend": backend, "profile": profile, "disp_reg_lambda": regularization,
              "strain_measure": "green_lagrange", "grid_rows": BAND_ROWS,
              "requested_stars": list(stars), "requested_subsets_px": list(sizes),
              "status": "running", "stars": {}}
    source_record = runner.HERE.parents[1] / "SOURCE_COMMIT"
    if source_record.is_file():
        report["source_commit"] = source_record.read_text(encoding="utf-8").strip()
    runner._write_json_new(output, report)
    try:
        for number in stars:
            report["active"] = {"star": number}
            star = STARS[number]
            images, archive_hash = _load_images(star, asset_root, catalog)
            star_report = {"archive_sha256": archive_hash, "jobs": []}
            report["stars"][str(number)] = star_report
            selected = [job for job in jobs if job["star"] == number]
            runner._freeze_jobs_with_product_support(selected, {number: images["reference"]})
            for job in selected:
                report["active"]["subset_px"] = job["subset_size"]
                print(f"Star {number}, subset {job['subset_size']} px", flush=True)
                star_report["jobs"].append(_measure(star, job, images, backend, regularization))
                _checkpoint(output, report)
            star_report["representative_scores"] = _summarize(star_report["jobs"])
        report["status"] = "complete"
        del report["active"]
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        _checkpoint(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=default_asset_root())
    parser.add_argument("--output", type=Path, required=True, help="A new JSON file for scores and settings")
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--profile", choices=PROFILES, default="balanced",
                        help="Displacement regularization: balanced (2500, default) or short-period (600)")
    parser.add_argument("--workers", type=int, default=0, help="CPU workers (0 selects automatically)")
    parser.add_argument("--stars", type=int, nargs="+", choices=STRAIN_STARS, default=STRAIN_STARS)
    parser.add_argument("--subsets", type=int, nargs="+", choices=SUBSET_SIZES, default=SUBSET_SIZES)
    args = parser.parse_args(argv)
    run(args.asset_root, args.output, args.stars, args.subsets, args.backend, args.workers, args.profile)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
