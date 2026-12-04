from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest


SUITE_ROOT = Path(__file__).resolve().parents[1]
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

import run_challenge1 as c1_runner
import run_challenge2 as c2_runner
import run_official_validation as orchestrator
import score_challenge2 as c2_scorer
from challenge2_definition import STARS, freeze_job_evaluation_support


def _c1_manifest(stage: str = "development_pilot") -> dict:
    coverage = {
        "nominal_requested_subset_point_count": 2510,
        "product_subset_point_count": 2259,
        "image_edge_preexcluded_subset_point_count": 251,
        "product_invalid_subset_point_count": 9,
        "finite_subset_point_count": 2250,
        "unavailable_subset_point_count": 260,
    }
    comparison_coverage = {
        "nominal_requested_subset_point_count": 2320,
        "product_subset_point_count": 2088,
        "image_edge_preexcluded_subset_point_count": 232,
        "product_invalid_subset_point_count": 8,
        "finite_subset_point_count": 2080,
        "unavailable_subset_point_count": 240,
    }
    return {
        "schema": orchestrator.C1_RUN_SCHEMA,
        "run_id": "c1-fixture-run",
        "evidence_stage": stage,
        "profile": "pilot",
        "settings_preset": "common",
        "campaign_plan": "challenge1_plan.json",
        "campaign_plan_schema": orchestrator.C1_PLAN_SCHEMA,
        "counts": {"selected_set_count": 19},
        "settings_by_set": {name: {} for name in orchestrator.C1_ALL_SETS},
        "code_unchanged_during_run": True,
        "input_contract_unchanged_during_run": True,
        "completion": {
            "planned_job_count": 251,
            "success_job_count": 250,
            "failure_job_count": 1,
            "planned_comparison_count": 232,
            "success_comparison_count": 231,
            "failure_comparison_count": 1,
            "scoring_completed": True,
            "score_summary": "score_summary.json",
            "coverage": coverage,
            "comparison_coverage": comparison_coverage,
            "publication_final_integrity_valid": stage == "publication_final",
        },
    }


def _c1_score(manifest: dict, stage: str = "development_pilot") -> dict:
    return {
        "schema": orchestrator.C1_SCORE_SCHEMA,
        "run_id": manifest["run_id"],
        "campaign_plan_sha256": manifest["campaign_plan_sha256"],
        "evidence_stage": stage,
        "scoring_provenance": {
            "campaign_plan_schema": orchestrator.C1_PLAN_SCHEMA,
            "campaign_plan_sha256": manifest["campaign_plan_sha256"],
        },
        "completion": {
            "coverage": manifest["completion"]["coverage"],
            "comparison_coverage": manifest["completion"]["comparison_coverage"],
        },
    }


def _write_c1_fixture(
    child: Path,
    manifest: dict,
    *,
    score_stage: str | None = None,
) -> None:
    plan = {
        "schema": orchestrator.C1_PLAN_SCHEMA,
        "run_id": manifest["run_id"],
        "evidence_stage": manifest["evidence_stage"],
        "settings_by_set": manifest["settings_by_set"],
    }
    orchestrator.write_json_new(child / "challenge1_plan.json", plan)
    orchestrator.write_json_new(
        child / "run_manifest_start.json",
        {
            "schema": orchestrator.C1_RUN_SCHEMA,
            "run_id": manifest["run_id"],
            "evidence_stage": manifest["evidence_stage"],
            "settings_by_set": manifest["settings_by_set"],
        },
    )
    plan_sha256 = orchestrator.sha256_file(child / "challenge1_plan.json")
    manifest["campaign_plan_sha256"] = plan_sha256
    manifest["completion"]["campaign_plan_sha256"] = plan_sha256
    completion = manifest["completion"]
    execution = {
        "schema": orchestrator.C1_EXECUTION_INDEX_SCHEMA,
        "run_id": manifest["run_id"],
        "campaign_plan": "challenge1_plan.json",
        "campaign_plan_schema": orchestrator.C1_PLAN_SCHEMA,
        "campaign_plan_sha256": plan_sha256,
        "planned_job_count": completion["planned_job_count"],
        "success_job_count": completion["success_job_count"],
        "failure_job_count": completion["failure_job_count"],
        "planned_comparison_count": completion["planned_comparison_count"],
        "success_comparison_count": completion["success_comparison_count"],
        "failure_comparison_count": completion["failure_comparison_count"],
        **completion["coverage"],
        "comparison_coverage": completion["comparison_coverage"],
    }
    orchestrator.write_json_new(child / "execution_index.json", execution)
    score = _c1_score(
        manifest,
        score_stage if score_stage is not None else manifest["evidence_stage"],
    )
    score["scoring_provenance"]["source_execution_index_sha256"] = (
        orchestrator.sha256_file(child / "execution_index.json")
    )
    orchestrator.write_json_new(child / "score_summary.json", score)
    orchestrator.write_json_new(child / "run_manifest.json", manifest)


def _freeze_fixture_support(jobs: list[dict], edge_columns: int = 4) -> None:
    for job in jobs:
        star = STARS[int(job["star"])]
        subset_size = int(job["subset_size"])
        half = subset_size // 2
        x = range(half + edge_columns, star.width_px - half - edge_columns)
        freeze_job_evaluation_support(job, x)
        job["product_support_probe"] = {
            "backend": "fixture",
            "grid_shape": [5, job["product_grid_point_count_per_pair"]],
            "analysis_rows": 5,
            "coordinate_source": "opencv_backend._poi0",
            "measured_before_target_analysis": True,
            "resolved_worker_count": 1,
        }


def _c2_plan(stage: str = "development_pilot", edge_columns: int = 4) -> dict:
    jobs = c2_runner._planned_jobs_with_workers(
        orchestrator.C2_STARS,
        orchestrator.C2_SUBSETS,
        "grid5",
        0,
    )
    _freeze_fixture_support(jobs, edge_columns)
    nominal = sum(
        job["planned_point_count_per_pair"] * len(job["pairs"]) for job in jobs
    )
    product = sum(
        job["product_grid_point_count_per_pair"] * len(job["pairs"])
        for job in jobs
    )
    return {
        "schema": c2_runner.PLAN_SCHEMA,
        "definition_schema": c2_runner.SCHEMA_VERSION,
        "evidence_stage": stage,
        "selected_stars": list(orchestrator.C2_STARS),
        "selected_subsets": list(orchestrator.C2_SUBSETS),
        "full_official_star_selection": True,
        "full_official_subset_selection": True,
        "point_support_accounting": {
            "counting_scope": "scored central row test scope",
            "nominal_roi_subset_point_count": nominal,
            "product_grid_point_count": product,
            "preanalysis_image_edge_excluded_point_count": nominal - product,
            "exclusion_reason": "fixed test reason",
        },
        "jobs": jobs,
    }


def _c2_summary(stage: str = "development_pilot") -> dict:
    jobs = _c2_plan(stage)["jobs"]
    records = []
    for job in jobs:
        for pair in job["pairs"]:
            records.append(
                {
                    "job_id": job["job_id"],
                    "pair": pair,
                    "status": "completed",
                }
            )
    assert len(records) == 60
    nominal = sum(
        job["planned_point_count_per_pair"] * len(job["pairs"]) for job in jobs
    )
    product_grid = sum(
        job["product_grid_point_count_per_pair"] * len(job["pairs"])
        for job in jobs
    )
    return {
        "schema": c2_runner.SUMMARY_SCHEMA,
        "evidence_stage": stage,
        "strain_profile": "grid5",
        "planned_job_count": 36,
        "planned_pair_count": 60,
        "completed_pair_count": 60,
        "failed_pair_count": 0,
        "point_support_accounting": {
            "counting_scope": "scored central row test scope",
            "nominal_roi_subset_point_count": nominal,
            "product_grid_point_count": product_grid,
            "preanalysis_image_edge_excluded_point_count": nominal - product_grid,
            "exclusion_reason": "fixed test reason",
        },
        "pair_records": records,
        "analysis_source_unchanged_during_run": True,
        "validation_source_unchanged_during_run": True,
        "git_commit_unchanged_during_run": True,
        "tracked_diff_unchanged_during_run": True,
        "campaign_state_unchanged_during_run": True,
        "official_inputs_unchanged_during_run": True,
        "publication_final_integrity_valid": stage == "publication_final",
    }


def _c2_score(plan_sha256: str, stage: str = "development_pilot") -> dict:
    accounting = _c2_summary(stage)["point_support_accounting"]
    nominal = accounting["nominal_roi_subset_point_count"]
    product_grid = accounting["product_grid_point_count"]
    preexcluded = accounting["preanalysis_image_edge_excluded_point_count"]
    return {
        "schema": orchestrator.C2_SCORE_SCHEMA,
        "evidence_stage": stage,
        "campaign_plan_sha256": plan_sha256,
        "denominators": {
            "planned_job_count": 36,
            "planned_pair_count": 60,
            "planned_point_count": nominal,
            "nominal_roi_subset_point_count": nominal,
            "product_grid_point_count": product_grid,
            "preanalysis_image_edge_excluded_point_count": preexcluded,
        },
        "outcomes": {
            "valid_job_metric_count": 36,
            "failed_job_metric_count": 0,
            "valid_pair_metric_count": 60,
            "failed_pair_metric_count": 0,
            "valid_point_count": product_grid,
            "postanalysis_invalid_point_count": 0,
            "failed_point_count": preexcluded,
        },
    }


def _write_stage_attempt_fixture(
    run_root: Path,
    stage: str,
    attempt: int = 1,
    *,
    commands: list[list[str]] | None = None,
    status: str = "passed",
) -> Path:
    attempt_dir = run_root / "stages" / stage / f"attempt-{attempt:03d}"
    planned = commands if commands is not None else [["fixture-command"]]
    orchestrator.write_json_new(
        attempt_dir / "start.json",
        {"started_utc": "fixture", "commands": planned},
    )
    executed = []
    for index, command in enumerate(planned, start=1):
        (attempt_dir / f"command-{index:02d}.log").write_text(
            f"fixture command {index}\n",
            encoding="utf-8",
        )
        executed.append({"command": command, "return_code": 0})
    orchestrator.write_json_new(
        attempt_dir / "completion.json",
        {"completed_utc": "fixture", "status": status, "commands": executed},
    )
    return attempt_dir


def _complete_c1_stage_fixture(
    run_root: Path,
    stage: str = orchestrator.STAGE_C1_COMMON,
    *,
    manifest: dict | None = None,
) -> tuple[Path, dict]:
    child = run_root / "children" / stage / "attempt-001"
    manifest = manifest if manifest is not None else _c1_manifest()
    _write_c1_fixture(child, manifest)
    frames = child / "frames"
    frames.mkdir()
    orchestrator.write_json_new(frames / "fixture-frame.json", {"sealed": True})
    (frames / "fixture-frame.npz").write_bytes(b"sealed-c1-raw-fixture")
    _write_stage_attempt_fixture(run_root, stage)
    completion = manifest["completion"]
    orchestrator.complete_stage(
        run_root,
        stage,
        attempt=1,
        evidence_stage=manifest["evidence_stage"],
        child=child,
        details={
            "planned_tiffs": completion["planned_job_count"],
            "successful_tiffs": completion["success_job_count"],
            "failed_tiffs": completion["failure_job_count"],
            "planned_comparisons": completion["planned_comparison_count"],
            "successful_comparisons": completion["success_comparison_count"],
            "failed_comparisons": completion["failure_comparison_count"],
        },
    )
    return child, manifest


def _write_complete_c2_child_fixture(
    run_root: Path,
    *,
    score_attempt: int = 1,
) -> tuple[Path, Path, Path]:
    stage = orchestrator.STAGE_C2_GRID5
    child = run_root / "children" / stage / "attempt-001"
    plan = _c2_plan()
    orchestrator.write_json_new(child / "campaign_plan.json", plan)
    summary = _c2_summary()
    plan_sha256 = orchestrator.sha256_file(child / "campaign_plan.json")
    summary["campaign_plan_sha256"] = plan_sha256
    orchestrator.write_json_new(child / "campaign_run_summary.json", summary)
    score_path = child / f"challenge2_score_attempt-{score_attempt:03d}.json"
    orchestrator.write_json_new(score_path, _c2_score(plan_sha256))
    pair_dir = child / "raw" / "fixture-job" / "deformed"
    orchestrator.write_json_new(pair_dir / "record.json", {"sealed": True})
    (pair_dir / "field.npz").write_bytes(b"sealed-c2-field-fixture")
    return child, score_path, pair_dir / "record.json"


def _complete_c2_stage_fixture(run_root: Path) -> tuple[Path, Path, Path]:
    stage = orchestrator.STAGE_C2_GRID5
    child, score_path, record_path = _write_complete_c2_child_fixture(run_root)
    _write_stage_attempt_fixture(run_root, stage)
    summary = json.loads(
        (child / "campaign_run_summary.json").read_text(encoding="utf-8")
    )
    score = json.loads(score_path.read_text(encoding="utf-8"))
    orchestrator.complete_stage(
        run_root,
        stage,
        attempt=1,
        evidence_stage="development_pilot",
        child=child,
        details={
            "planned_conditions": summary["planned_job_count"],
            "accounted_conditions": len(
                {row["job_id"] for row in summary["pair_records"]}
            ),
            "planned_pairs": summary["planned_pair_count"],
            "successful_pairs": summary["completed_pair_count"],
            "failed_pairs": summary["failed_pair_count"],
            "valid_condition_metrics": score["outcomes"]["valid_job_metric_count"],
            "failed_condition_metrics": score["outcomes"]["failed_job_metric_count"],
            "valid_pair_metrics": score["outcomes"]["valid_pair_metric_count"],
            "failed_pair_metrics": score["outcomes"]["failed_pair_metric_count"],
            "score": orchestrator.relative_to_run(score_path, run_root),
        },
    )
    return child, score_path, record_path


def _complete_participant_stage_fixture(run_root: Path) -> Path:
    stage = orchestrator.STAGE_PARTICIPANT
    child = run_root / "children" / stage / "attempt-001"
    report_path = child / "participant_mei_summary.json"
    coverage = {
        "expected_source_files": 54,
        "present_nonempty_source_files": 52,
        "present_empty_source_files": 2,
        "missing_source_files": 0,
        "parser_failure_count": 0,
        "input_contract_complete": True,
        "parser_complete": True,
    }
    orchestrator.write_json_new(report_path, {"coverage": coverage})
    _write_stage_attempt_fixture(run_root, stage)
    orchestrator.complete_stage(
        run_root,
        stage,
        attempt=1,
        evidence_stage="development_pilot",
        child=child,
        details={
            "report": orchestrator.relative_to_run(report_path, run_root),
            **{
                key: coverage[key]
                for key in (
                    "expected_source_files",
                    "present_nonempty_source_files",
                    "present_empty_source_files",
                    "missing_source_files",
                    "parser_failure_count",
                )
            },
        },
    )
    return report_path


def _complete_preflight_stage_fixture(run_root: Path) -> Path:
    stage = orchestrator.STAGE_PREFLIGHT
    attempt = _write_stage_attempt_fixture(run_root, stage)
    report_path = attempt / "asset_report.json"
    orchestrator.write_json_new(
        report_path,
        {
            "complete": True,
            "planned_sets": 25,
            "present_sets": 25,
            "valid_sets": 25,
            "truth_assets": {
                "complete": True,
                "planned_truth_assets": 4,
                "valid_truth_assets": 4,
            },
        },
    )
    orchestrator.complete_stage(
        run_root,
        stage,
        attempt=1,
        evidence_stage="development_pilot",
        child=None,
        details={
            "asset_report": orchestrator.relative_to_run(report_path, run_root),
            "official_sets_valid": 25,
            "official_sets_planned": 25,
            "truth_assets_valid": 4,
            "truth_assets_planned": 4,
            "test_file_count": 5,
            "pytest_passed": 1,
            "pytest_skipped": 0,
            "test_command_failures": 0,
            "product_full_suite_required": False,
            "product_full_suite_evidence": None,
        },
    )
    return report_path


@pytest.fixture
def unchanged_git_state(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Give artifact checks a stable checkout independent of the test host."""
    record = {
        "head": "a" * 40,
        "head_readable": True,
        "status_readable": True,
        "clean_including_untracked": True,
        "status_porcelain": [],
        "status_sha256": "1" * 64,
        "tracked_diff_readable": True,
        "tracked_diff_sha256": "2" * 64,
    }
    monkeypatch.setattr(orchestrator, "git_record", lambda: dict(record))
    return record


def _write_campaign_manifest(run_root: Path, mode: str) -> dict:
    manifest = {
        "schema": orchestrator.SCHEMA,
        "run_id": run_root.name,
        "mode": mode,
        "evidence_stage": orchestrator.evidence_stage_for_mode(mode),
        "git": orchestrator.git_record(),
        "source_files": orchestrator.file_records(orchestrator.source_paths()),
    }
    orchestrator.write_json_new(run_root / "run_manifest_start.json", manifest)
    return manifest


def test_frozen_scope_matches_protocol() -> None:
    orchestrator.validate_frozen_protocol()
    assert len(orchestrator.CONDITION_FIT_SETS) == 9
    assert orchestrator.PLANNED_DENOMINATORS["official_group_count"] == 25
    assert orchestrator.PLANNED_DENOMINATORS["challenge1_tiff_count"] == 251
    assert orchestrator.PLANNED_DENOMINATORS["challenge1_comparison_count"] == 232
    assert orchestrator.PLANNED_DENOMINATORS["challenge1_truth_input_count"] == 4
    assert orchestrator.PLANNED_DENOMINATORS["challenge2_condition_count"] == 36
    assert orchestrator.PLANNED_DENOMINATORS["challenge2_image_pair_count"] == 60


@pytest.mark.parametrize("stage", orchestrator.FULL_STAGE_ORDER)
def test_every_stage_has_a_dry_run_command_plan(stage: str, tmp_path: Path) -> None:
    commands = orchestrator.command_plan(
        stage,
        evidence_stage="publication_final",
        asset_root=orchestrator.DEFAULT_ASSET_ROOT,
        participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
        run_root=tmp_path / "run",
        attempt=1,
        n_workers=0,
    )
    assert commands
    flattened = [item for command in commands for item in command]
    if stage.startswith("c1-") or stage == orchestrator.STAGE_C2_GRID5:
        assert "--evidence-stage" in flattened
        assert "publication_final" in flattened
    if stage.startswith("c1-"):
        asset_index = flattened.index("--asset-root")
        assert flattened[asset_index + 1] == str(orchestrator.DEFAULT_ASSET_ROOT)


def test_publication_preflight_includes_product_full_suite_but_development_does_not(
    tmp_path: Path,
) -> None:
    publication = orchestrator.command_plan(
        orchestrator.STAGE_PREFLIGHT,
        evidence_stage="publication_final",
        asset_root=orchestrator.DEFAULT_ASSET_ROOT,
        participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
        run_root=tmp_path,
        attempt=1,
        n_workers=0,
    )
    development = orchestrator.command_plan(
        orchestrator.STAGE_PREFLIGHT,
        evidence_stage="development_pilot",
        asset_root=orchestrator.DEFAULT_ASSET_ROOT,
        participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
        run_root=tmp_path,
        attempt=1,
        n_workers=0,
    )
    assert sum(orchestrator.is_product_full_suite_command(row) for row in publication) == 1
    assert not any(orchestrator.is_product_full_suite_command(row) for row in development)


def test_condition_fit_command_uses_only_frozen_preset(tmp_path: Path) -> None:
    command = orchestrator.command_plan(
        orchestrator.STAGE_C1_CONDITION,
        evidence_stage="development_pilot",
        asset_root=orchestrator.DEFAULT_ASSET_ROOT,
        participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
        run_root=tmp_path,
        attempt=1,
        n_workers=0,
    )[0]
    assert command[command.index("--settings-preset") + 1] == "official_condition_fit_v1"
    selected = command[command.index("--sets") + 1].split(",")
    assert tuple(selected) == orchestrator.CONDITION_FIT_SETS


def test_c2_command_fixes_all_stars_subsets_and_grid5(tmp_path: Path) -> None:
    command = orchestrator.command_plan(
        orchestrator.STAGE_C2_GRID5,
        evidence_stage="development_pilot",
        asset_root=orchestrator.DEFAULT_ASSET_ROOT,
        participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
        run_root=tmp_path,
        attempt=1,
        n_workers=0,
    )[0]
    assert command[command.index("--stars") + 1] == "1,2,3,4,5,6"
    assert command[command.index("--subsets") + 1] == "9,19,29,39,49,59"
    assert command[command.index("--strain-profile") + 1] == "grid5"
    assert command[command.index("--n-workers") + 1] == "0"


def test_requested_worker_count_is_forwarded_to_both_challenges(tmp_path: Path) -> None:
    for stage in (orchestrator.STAGE_C1_COMMON, orchestrator.STAGE_C2_GRID5):
        command = orchestrator.command_plan(
            stage,
            evidence_stage="development_pilot",
            asset_root=orchestrator.DEFAULT_ASSET_ROOT,
            participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
            run_root=tmp_path,
            attempt=1,
            n_workers=4,
        )[0]
        assert command[command.index("--n-workers") + 1] == "4"


def test_dry_run_payload_makes_no_directory(tmp_path: Path) -> None:
    run_root = tmp_path / "idics-dev-20260824T123456Z"
    assert not run_root.exists()
    payload = orchestrator.dry_run_payload(
        "development",
        (orchestrator.STAGE_C1_COMMON,),
        asset_root=orchestrator.DEFAULT_ASSET_ROOT,
        participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
        n_workers=0,
        run_root=run_root,
    )
    assert payload["writes_performed"] is False
    assert "analysis_readiness" not in payload
    assert payload["automatic_parameter_changes_from_results"] is False
    assert payload["candidate_run_root"] == str(run_root.resolve())
    budget = payload["output_path_budget"]
    assert budget["windows_safe_limit_chars"] == 247
    assert budget["max_path_chars"] > 0
    assert isinstance(budget["within_limit"], bool)
    assert budget["headroom_chars"] == (
        budget["windows_safe_limit_chars"] - budget["max_path_chars"]
    )
    assert budget["longest_candidate"]["path_chars"] == budget["max_path_chars"]
    assert not run_root.exists()


def test_stage_headings_pair_the_stored_id_with_a_plain_label() -> None:
    assert set(orchestrator.STAGE_LABELS) == set(orchestrator.FULL_STAGE_ORDER)
    for stage in orchestrator.FULL_STAGE_ORDER:
        heading = orchestrator.stage_display(stage)
        assert heading.startswith(f"{stage} (")
        assert heading.endswith(")")
    assert orchestrator.stage_display("c1-common-pilot") == (
        "c1-common-pilot (Challenge 1, common setting, all 19 series)"
    )
    assert orchestrator.stage_display("c2-grid5") == (
        "c2-grid5 (Challenge 2, Stars 1-6 at six subset sizes)"
    )
    assert orchestrator.stage_display("future-stage") == "future-stage"


def test_help_explains_modes_input_roots_and_worker_request(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "500")
    with pytest.raises(SystemExit) as exit_info:
        orchestrator.parse_args(["--help"])
    assert exit_info.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "(default: development; omit with --resume)" in text
    assert "publication-final needs a clean Git checkout and the full product tests" in text
    assert "(default: work/runs)" in text
    assert "(default: work/official_downloads)" in text
    assert "folder with the 54 official participant result files" in text
    assert "0 (default) uses product hardware auto-detection" in text
    assert text.count("with --resume the stored") == 3
    assert text.count("must be below work/") == 3


def test_path_budget_uses_all_real_catalog_tiffs_and_output_families() -> None:
    run_root = orchestrator.DEFAULT_RUNS_ROOT / "idics-dev-20260824T123456Z"
    report = orchestrator.output_path_budget_report(
        run_root,
        orchestrator.FULL_STAGE_ORDER,
    )

    assert report["challenge1_catalog_tiff_count"] == 251
    categories = report["category_maxima"]
    assert {
        "challenge1_profile",
        "challenge1_frame_record",
        "challenge1_raw_final",
        "challenge1_raw_temporary",
        "challenge2_raw",
        "challenge2_score",
        "participant_report",
        "stage_log",
        "stage_seal",
        "orchestrator_temporary",
        "root_record",
    } <= set(categories)
    assert report["longest_candidate"]["category"] == "challenge1_profile"
    assert "c1-official-density" in report["longest_candidate"]["relative_path"]
    assert "50pix-test1" in report["longest_candidate"]["relative_path"]


@pytest.mark.parametrize(
    ("mode", "prefix"),
    (
        ("preflight", "idics-pre-"),
        ("development", "idics-dev-"),
        ("publication-final", "idics-pub-"),
    ),
)
def test_short_run_roots_pass_windows_safe_path_budget(
    mode: str,
    prefix: str,
) -> None:
    run_id = orchestrator.new_run_id(mode)
    assert run_id.startswith(prefix)
    report = orchestrator.require_output_path_budget(
        Path("C:/s/work/runs") / run_id,
        orchestrator.stage_order_for_mode(mode),
    )
    assert report["within_limit"] is True
    # The 247-character limit reserves 12 characters below the legacy
    # Windows 259-character visible-path boundary; zero headroom is allowed.
    assert report["headroom_chars"] >= 0
    legacy_visible_limit = report["windows_safe_limit_chars"] + 12
    assert legacy_visible_limit - report["max_path_chars"] >= 12


def test_output_path_boundary_accepts_247_and_rejects_248_characters() -> None:
    base = Path("C:/s/work/tmp/path-budget-boundary")
    short_root = base / "run"
    short_report = orchestrator.output_path_budget_report(
        short_root,
        orchestrator.FULL_STAGE_ORDER,
    )
    padding = (
        orchestrator.WINDOWS_SAFE_PATH_LIMIT
        - int(short_report["max_path_chars"])
        - 1
    )
    assert padding > 0
    boundary_root = base / ("x" * padding) / "run"

    report = orchestrator.require_output_path_budget(
        boundary_root,
        orchestrator.FULL_STAGE_ORDER,
    )

    assert report["max_path_chars"] == orchestrator.WINDOWS_SAFE_PATH_LIMIT
    assert report["within_limit"] is True
    assert report["headroom_chars"] == 0

    over_limit_root = base / ("x" * (padding + 1)) / "run"
    over_limit_report = orchestrator.output_path_budget_report(
        over_limit_root,
        orchestrator.FULL_STAGE_ORDER,
    )
    assert over_limit_report["max_path_chars"] == (
        orchestrator.WINDOWS_SAFE_PATH_LIMIT + 1
    )
    assert over_limit_report["within_limit"] is False
    assert over_limit_report["headroom_chars"] == -1
    with pytest.raises(orchestrator.CampaignError, match=r"maximum=248 chars"):
        orchestrator.require_output_path_budget_report(over_limit_report)


def test_start_manifest_records_path_budget_and_resume_rejects_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_root = tmp_path / "idics-pre-20260824T123456Z"
    run_root.mkdir()
    report = orchestrator.require_output_path_budget(
        run_root,
        orchestrator.stage_order_for_mode("preflight"),
    )

    manifest = orchestrator.create_start_manifest(
        run_root,
        mode="preflight",
        asset_root=orchestrator.DEFAULT_ASSET_ROOT,
        participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
        n_workers=0,
        path_budget=report,
    )
    start_path = run_root / "run_manifest_start.json"
    stored = orchestrator.load_json(start_path)
    assert manifest["output_path_budget"] == report
    assert stored["output_path_budget"] == report
    assert orchestrator.require_resume_output_path_budget(
        run_root,
        "preflight",
        stored,
    ) == report

    stored["output_path_budget"]["headroom_chars"] += 1
    start_path.write_text(json.dumps(stored), encoding="utf-8")
    monkeypatch.setattr(
        orchestrator,
        "require_below_work",
        lambda path, _label, **_kwargs: Path(path).resolve(),
    )
    monkeypatch.setattr(orchestrator, "require_product_python", lambda: None)
    monkeypatch.setattr(
        orchestrator,
        "execute_campaign",
        lambda *_args, **_kwargs: pytest.fail(
            "stage execution ran after a stored path budget mismatch"
        ),
    )
    with pytest.raises(
        orchestrator.CampaignError,
        match=r"stored output_path_budget in run_manifest_start\.json differs",
    ):
        orchestrator.main(["--resume", str(run_root)])


def test_legacy_start_manifest_without_path_budget_uses_current_gate(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "legacy-preflight-run"
    legacy_manifest = _write_campaign_manifest(run_root, "preflight")
    assert "output_path_budget" not in legacy_manifest

    report = orchestrator.require_resume_output_path_budget(
        run_root,
        "preflight",
        legacy_manifest,
    )
    assert report["within_limit"] is True
    assert report["challenge1_catalog_tiff_count"] == 251


def test_known_274_character_c1_path_is_rejected_before_run_root_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "known-failed"
    base = Path(os.path.abspath(orchestrator.WORK_ROOT / "tmp" / "path-budget-test"))
    padding = 198 - len(str(base)) - len(run_id) - 2
    assert padding > 0
    runs_root = base / ("x" * padding)
    run_root = runs_root / run_id
    assert len(str(run_root)) == 198
    assert not runs_root.exists()

    candidates, catalog_count = orchestrator.planned_output_path_candidates(
        run_root,
        orchestrator.FULL_STAGE_ORDER,
    )
    assert catalog_count == 251
    known_frame = next(
        row
        for row in candidates
        if row["relative_path"]
        == (
            "children/c1-common-pilot/attempt-999/frames/"
            "000_sample1_000_trxy_s2_00.json"
        )
    )
    assert known_frame["path_chars"] == 274

    monkeypatch.setattr(orchestrator, "require_product_python", lambda: None)
    with pytest.raises(
        orchestrator.CampaignError,
        match=r"maximum=\d+ chars, limit=247 chars, longest=.*shorter --runs-root",
    ):
        orchestrator.main(
            [
                "development",
                "--runs-root",
                str(runs_root),
                "--run-id",
                run_id,
            ]
        )
    assert not runs_root.exists()


def test_long_resume_root_is_rejected_before_stage_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "known-failed-resume"
    base = Path(os.path.abspath(tmp_path / "resume-path-budget"))
    padding = 198 - len(str(base)) - len(run_id) - 2
    assert padding > 0
    run_root = base / ("x" * padding) / run_id
    run_root.mkdir(parents=True)
    assert len(str(run_root)) == 198

    manifest = {
        "asset_root": str(orchestrator.DEFAULT_ASSET_ROOT),
        "participant_results_root": str(orchestrator.DEFAULT_PARTICIPANT_ROOT),
        "fixed_parameters": {
            "challenge1_requested_worker_count": 0,
            "challenge2_requested_worker_count": 0,
        },
    }
    monkeypatch.setattr(
        orchestrator,
        "require_below_work",
        lambda path, _label, **_kwargs: Path(path).resolve(),
    )
    monkeypatch.setattr(orchestrator, "validate_frozen_protocol", lambda: None)
    monkeypatch.setattr(orchestrator, "require_product_python", lambda: None)
    monkeypatch.setattr(
        orchestrator,
        "resume_manifest",
        lambda _run_root, _mode: ("development", manifest),
    )
    monkeypatch.setattr(
        orchestrator,
        "execute_campaign",
        lambda *_args, **_kwargs: pytest.fail(
            "stage execution ran before the resume path budget gate"
        ),
    )

    with pytest.raises(
        orchestrator.CampaignError,
        match=r"maximum=\d+ chars, limit=247 chars, longest=.*shorter --runs-root",
    ):
        orchestrator.main(["--resume", str(run_root)])
    assert list(run_root.iterdir()) == []


def test_publication_gate_requires_readable_clean_commit() -> None:
    ok, reasons = orchestrator.publication_gate(
        {"head_readable": True, "status_readable": True, "clean_including_untracked": True}
    )
    assert ok and not reasons
    ok, reasons = orchestrator.publication_gate(
        {"head_readable": True, "status_readable": True, "clean_including_untracked": False}
    )
    assert not ok
    assert any("tracked or untracked" in reason for reason in reasons)
    for record, expected in (
        (
            {"head_readable": False, "status_readable": True, "clean_including_untracked": True},
            "HEAD commit is not readable",
        ),
        (
            {"head_readable": True, "status_readable": False, "clean_including_untracked": True},
            "status is not readable",
        ),
    ):
        ok, reasons = orchestrator.publication_gate(record)
        assert not ok
        assert any(expected in reason for reason in reasons)


def test_product_full_suite_evidence_is_bound_to_clean_commit_and_source_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root = tmp_path / "run"
    attempt = run_root / "stages" / orchestrator.STAGE_PREFLIGHT / "attempt-001"
    log_path = attempt / "command-01.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_text(
        "142 passed in 10.0s\n合計: 1 実行プロセス / 失敗 0 件 / 10 秒\n",
        encoding="utf-8",
    )
    clean_git = {
        "head": "a" * 40,
        "head_readable": True,
        "status_readable": True,
        "clean_including_untracked": True,
        "status_porcelain": [],
        "status_sha256": "0" * 64,
    }
    monkeypatch.setattr(orchestrator, "git_record", lambda: clean_git)
    start = {
        "git": clean_git,
        "source_files": orchestrator.file_records(orchestrator.source_paths()),
    }
    orchestrator.write_json_new(run_root / "run_manifest_start.json", start)
    command = [
        "powershell",
        "-File",
        str(orchestrator.PRODUCT_FULL_SUITE_SCRIPT),
        "-Full",
    ]
    orchestrator.write_json_new(
        attempt / "start.json",
        {"started_utc": "fixture", "commands": [command]},
    )
    evidence = orchestrator.build_product_full_suite_evidence(
        run_root=run_root,
        command=command,
        result={
            "stdout": log_path.read_text(encoding="utf-8"),
            "return_code": 0,
            "elapsed_seconds": 10.0,
        },
        log_path=log_path,
        start_manifest=start,
    )
    assert evidence["publication_final_gate_satisfied"] is True
    evidence_path = attempt / "product_full_suite_evidence.json"
    orchestrator.write_json_new(evidence_path, evidence)
    orchestrator.write_json_new(
        attempt / "completion.json",
        {
            "completed_utc": "fixture",
            "status": "passed",
            "commands": [{"command": command, "return_code": 0}],
        },
    )
    asset_report_path = attempt / "asset_report.json"
    orchestrator.write_json_new(
        asset_report_path,
        {
            "complete": True,
            "planned_sets": 25,
            "valid_sets": 25,
            "truth_assets": {
                "complete": True,
                "planned_truth_assets": 4,
                "valid_truth_assets": 4,
            },
        },
    )
    orchestrator.complete_stage(
        run_root,
        orchestrator.STAGE_PREFLIGHT,
        attempt=1,
        evidence_stage="publication_final",
        child=None,
        details={
            "asset_report": orchestrator.relative_to_run(asset_report_path, run_root),
            "official_sets_valid": 25,
            "official_sets_planned": 25,
            "truth_assets_valid": 4,
            "truth_assets_planned": 4,
            "test_file_count": 5,
            "pytest_passed": 1,
            "pytest_skipped": 0,
            "test_command_failures": 0,
            "product_full_suite_required": True,
            "product_full_suite_evidence": orchestrator.relative_to_run(
                evidence_path, run_root
            ),
        },
    )
    assert orchestrator.require_product_full_suite_evidence(run_root, start) == evidence
    # Each binding must reject on its own; the accepted case above is the control.
    stale_start = {
        **start,
        "source_files": [dict(record) for record in start["source_files"]],
    }
    stale_start["source_files"][0]["sha256"] = "f" * 64
    with pytest.raises(orchestrator.CampaignError, match="stale, or invalid"):
        orchestrator.require_product_full_suite_evidence(run_root, stale_start)
    monkeypatch.setattr(
        orchestrator,
        "git_record",
        lambda: {**clean_git, "clean_including_untracked": False},
    )
    with pytest.raises(orchestrator.CampaignError, match="stale, or invalid"):
        orchestrator.require_product_full_suite_evidence(run_root, start)
    monkeypatch.setattr(orchestrator, "git_record", lambda: clean_git)
    original_log = log_path.read_bytes()
    log_path.write_bytes(original_log + b"tampered\n")
    # A changed log is caught by the completed-artifact check before the evidence binding.
    with pytest.raises(orchestrator.CampaignError, match="changed, are missing, or gained an extra file"):
        orchestrator.require_product_full_suite_evidence(run_root, start)
    log_path.write_bytes(original_log)
    assert orchestrator.require_product_full_suite_evidence(run_root, start) == evidence
    monkeypatch.setattr(
        orchestrator,
        "git_record",
        lambda: {**clean_git, "head": "b" * 40},
    )
    with pytest.raises(orchestrator.CampaignError, match="stale, or invalid"):
        orchestrator.require_product_full_suite_evidence(run_root, start)


def test_challenge1_publication_gate_rejects_dirty() -> None:
    with pytest.raises(RuntimeError, match="clean Git worktree"):
        c1_runner._require_publication_final_git(
            {"head_command_ok": True, "head": "a" * 40, "repository_dirty": True}
        )


def test_challenge2_publication_gate_rejects_dirty() -> None:
    with pytest.raises(RuntimeError, match="clean Git worktree"):
        c2_runner._require_publication_final_git(
            {"git_commit": "a" * 40, "git_status_readable": True, "git_dirty": True}
        )


def test_challenge1_publication_head_must_remain_clean_and_same() -> None:
    start = {"head": "a" * 40, "repository_dirty": False}
    assert c1_runner._publication_git_unchanged(
        start, {"head": "a" * 40, "repository_dirty": False}
    )
    assert not c1_runner._publication_git_unchanged(
        start, {"head": "b" * 40, "repository_dirty": False}
    )
    assert not c1_runner._publication_git_unchanged(
        start, {"head": "a" * 40, "repository_dirty": True}
    )


def test_write_once_json_refuses_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    orchestrator.write_json_new(path, {"first": True})
    with pytest.raises(FileExistsError):
        orchestrator.write_json_new(path, {"second": True})


def test_attempt_number_never_reuses_existing_output(tmp_path: Path) -> None:
    (tmp_path / "stages" / "x" / "attempt-001").mkdir(parents=True)
    (tmp_path / "children" / "x" / "attempt-003").mkdir(parents=True)
    assert orchestrator.next_attempt(tmp_path, "x") == 4


def test_preflight_report_tamper_is_rejected_on_resume(tmp_path: Path) -> None:
    run_root = tmp_path / "preflight-run"
    _write_campaign_manifest(run_root, "preflight")
    report_path = _complete_preflight_stage_fixture(run_root)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["valid_sets"] = 24
    report_path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(orchestrator.CampaignError, match="completed artifacts changed"):
        orchestrator.resume_manifest(run_root, "preflight")


def test_completed_stage_resume_rejects_tampered_start_manifest(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "tampered-start-run"
    _write_campaign_manifest(run_root, "preflight")
    _complete_preflight_stage_fixture(run_root)
    start_path = run_root / "run_manifest_start.json"
    changed = json.loads(start_path.read_text(encoding="utf-8"))
    changed["asset_root"] = "C:/forged-official-inputs"
    start_path.write_text(json.dumps(changed), encoding="utf-8")

    with pytest.raises(orchestrator.CampaignError, match="completed artifacts changed"):
        orchestrator.resume_manifest(run_root, "preflight")


def test_completed_stage_resume_rejects_missing_start_manifest(tmp_path: Path) -> None:
    run_root = tmp_path / "missing-start-run"
    _write_campaign_manifest(run_root, "preflight")
    _complete_preflight_stage_fixture(run_root)
    (run_root / "run_manifest_start.json").unlink()

    with pytest.raises(orchestrator.CampaignError, match="start manifest is missing"):
        orchestrator.resume_manifest(run_root, "preflight")


@pytest.mark.usefixtures("unchanged_git_state")
def test_c1_score_tamper_is_rejected_on_resume(tmp_path: Path) -> None:
    run_root = tmp_path / "development-run"
    _write_campaign_manifest(run_root, "development")
    child, _ = _complete_c1_stage_fixture(run_root)
    score_path = child / "score_summary.json"
    score = json.loads(score_path.read_text(encoding="utf-8"))
    score["tampered_metric"] = 1.0
    score_path.write_text(json.dumps(score), encoding="utf-8")

    with pytest.raises(orchestrator.CampaignError, match="completed artifacts changed"):
        orchestrator.resume_manifest(run_root, "development")


@pytest.mark.parametrize("target", ("score", "record"))
@pytest.mark.usefixtures("unchanged_git_state")
def test_c2_score_or_raw_record_tamper_is_rejected_on_resume(
    tmp_path: Path,
    target: str,
) -> None:
    run_root = tmp_path / f"development-{target}"
    _write_campaign_manifest(run_root, "development")
    _, score_path, record_path = _complete_c2_stage_fixture(run_root)
    path = score_path if target == "score" else record_path
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")

    with pytest.raises(orchestrator.CampaignError, match="completed artifacts changed"):
        orchestrator.resume_manifest(run_root, "development")


@pytest.mark.usefixtures("unchanged_git_state")
def test_participant_report_tamper_is_rejected_on_resume(tmp_path: Path) -> None:
    run_root = tmp_path / "participant-run"
    _write_campaign_manifest(run_root, "development")
    report_path = _complete_participant_stage_fixture(run_root)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["coverage"]["parser_failure_count"] = 1
    report_path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(orchestrator.CampaignError, match="completed artifacts changed"):
        orchestrator.resume_manifest(run_root, "development")


@pytest.mark.usefixtures("unchanged_git_state")
def test_added_critical_child_artifact_is_rejected_on_resume(tmp_path: Path) -> None:
    run_root = tmp_path / "extra-artifact-run"
    _write_campaign_manifest(run_root, "development")
    child, _, _ = _complete_c2_stage_fixture(run_root)
    (child / "unexpected-critical-result.json").write_text("{}", encoding="utf-8")

    with pytest.raises(orchestrator.CampaignError, match="gained an extra file"):
        orchestrator.resume_manifest(run_root, "development")


def test_unchanged_sealed_c1_stage_is_verified_and_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_root = tmp_path / "unchanged-run"
    _write_campaign_manifest(run_root, "development")
    _complete_c1_stage_fixture(run_root)
    monkeypatch.setattr(
        orchestrator,
        "run_logged",
        lambda *args, **kwargs: pytest.fail("sealed completed stage was rerun"),
    )

    orchestrator.execute_c1_stage(
        run_root,
        orchestrator.STAGE_C1_COMMON,
        evidence_stage="development_pilot",
        asset_root=orchestrator.DEFAULT_ASSET_ROOT,
        participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
        n_workers=0,
        planned_tiffs=251,
        planned_comparisons=232,
        selected_sets=19,
        profile="pilot",
        preset="common",
        expected_sets=orchestrator.C1_ALL_SETS,
    )
    assert orchestrator.is_stage_complete(
        run_root, orchestrator.STAGE_C1_COMMON
    )


def test_c1_interruption_adopts_and_seals_its_actual_command_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_root = tmp_path / "c1-interruption-run"
    _write_campaign_manifest(run_root, "development")
    stage = orchestrator.STAGE_C1_COMMON
    child = run_root / "children" / stage / "attempt-001"
    _write_c1_fixture(child, _c1_manifest())
    attempt_dir = _write_stage_attempt_fixture(run_root, stage, 1)
    # Model a forced interruption after the child runner returned and wrote a
    # complete child, but before the outer wrapper could write completion.json.
    (attempt_dir / "completion.json").unlink()
    monkeypatch.setattr(
        orchestrator,
        "run_logged",
        lambda *args, **kwargs: pytest.fail("completed C1 child was rerun"),
    )

    orchestrator.execute_c1_stage(
        run_root,
        stage,
        evidence_stage="development_pilot",
        asset_root=orchestrator.DEFAULT_ASSET_ROOT,
        participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
        n_workers=0,
        planned_tiffs=251,
        planned_comparisons=232,
        selected_sets=19,
        profile="pilot",
        preset="common",
        expected_sets=orchestrator.C1_ALL_SETS,
    )
    completion = json.loads(
        orchestrator.stage_complete_path(run_root, stage).read_text(encoding="utf-8")
    )
    seal = json.loads(
        orchestrator.stage_artifact_seal_path(run_root, stage).read_text(
            encoding="utf-8"
        )
    )
    attempt_relative = orchestrator.relative_to_run(attempt_dir, run_root)
    log_relative = orchestrator.relative_to_run(
        attempt_dir / "command-01.log", run_root
    )
    assert completion["attempt"] == 1
    assert completion["command_attempts"] == [1]
    assert completion["command_attempt_evidence"] == [
        {
            "attempt": 1,
            "role": "challenge1_child_generation",
            "completion_state": "interrupted_without_completion_record",
            "completion_record_present": False,
            "planned_command_count": 1,
            "executed_command_count": 1,
            "sealed_command_log_count": 1,
            "adopted_contribution": True,
        }
    ]
    assert attempt_relative in seal["critical_roots"]
    assert log_relative in {row["path"] for row in seal["artifacts"]}

    (attempt_dir / "command-01.log").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(orchestrator.CampaignError, match="completed artifacts changed"):
        orchestrator.is_stage_complete(run_root, stage)


def test_c1_unreadable_completion_is_not_treated_as_forced_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_root = tmp_path / "c1-unreadable-completion"
    _write_campaign_manifest(run_root, "development")
    stage = orchestrator.STAGE_C1_COMMON
    child = run_root / "children" / stage / "attempt-001"
    _write_c1_fixture(child, _c1_manifest())
    attempt_dir = _write_stage_attempt_fixture(run_root, stage, 1)
    (attempt_dir / "completion.json").write_text("{broken", encoding="utf-8")
    monkeypatch.setattr(
        orchestrator,
        "run_logged",
        lambda *args, **kwargs: pytest.fail("completed C1 child was rerun"),
    )

    with pytest.raises(orchestrator.CampaignError, match="completion record is unreadable"):
        orchestrator.execute_c1_stage(
            run_root,
            stage,
            evidence_stage="development_pilot",
            asset_root=orchestrator.DEFAULT_ASSET_ROOT,
            participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
            n_workers=0,
            planned_tiffs=251,
            planned_comparisons=232,
            selected_sets=19,
            profile="pilot",
            preset="common",
            expected_sets=orchestrator.C1_ALL_SETS,
        )
    assert not orchestrator.stage_complete_path(run_root, stage).exists()
    assert not orchestrator.stage_artifact_seal_path(run_root, stage).exists()


@pytest.mark.parametrize("tampered_attempt", (1, 2))
def test_c2_raw_resume_seals_raw_and_scorer_command_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tampered_attempt: int,
) -> None:
    run_root = tmp_path / f"c2-interruption-{tampered_attempt}"
    _write_campaign_manifest(run_root, "development")
    stage = orchestrator.STAGE_C2_GRID5
    child, _, _ = _write_complete_c2_child_fixture(
        run_root,
        score_attempt=2,
    )
    raw_attempt = _write_stage_attempt_fixture(
        run_root,
        stage,
        1,
        commands=[["run-challenge2"], ["initial-score"]],
        status="failed",
    )
    # Model a completed raw-pair summary with an unfinished scoring command
    # and no wrapper completion record.
    (raw_attempt / "command-02.log").unlink()
    (raw_attempt / "completion.json").unlink()
    scorer_attempt = _write_stage_attempt_fixture(
        run_root,
        stage,
        2,
        commands=[["resume-score"]],
    )
    monkeypatch.setattr(
        orchestrator,
        "run_logged",
        lambda *args, **kwargs: pytest.fail("completed C2 child was rerun"),
    )

    orchestrator.execute_c2_stage(
        run_root,
        evidence_stage="development_pilot",
        asset_root=orchestrator.DEFAULT_ASSET_ROOT,
        participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
        n_workers=0,
    )
    completion = json.loads(
        orchestrator.stage_complete_path(run_root, stage).read_text(encoding="utf-8")
    )
    seal = json.loads(
        orchestrator.stage_artifact_seal_path(run_root, stage).read_text(
            encoding="utf-8"
        )
    )
    assert completion["attempt"] == 2
    assert completion["command_attempts"] == [1, 2]
    assert completion["command_attempt_evidence"][0] == {
        "attempt": 1,
        "role": "challenge2_raw_child_generation",
        "completion_state": "interrupted_without_completion_record",
        "completion_record_present": False,
        "planned_command_count": 2,
        "executed_command_count": 1,
        "sealed_command_log_count": 1,
        "adopted_contribution": True,
    }
    assert completion["command_attempt_evidence"][1]["completion_state"] == "passed"
    assert completion["child"] == orchestrator.relative_to_run(child, run_root)
    expected_roots = {
        orchestrator.relative_to_run(raw_attempt, run_root),
        orchestrator.relative_to_run(scorer_attempt, run_root),
        orchestrator.relative_to_run(child, run_root),
    }
    assert expected_roots.issubset(set(seal["critical_roots"]))
    sealed_paths = {row["path"] for row in seal["artifacts"]}
    for attempt_dir in (raw_attempt, scorer_attempt):
        assert orchestrator.relative_to_run(
            attempt_dir / "command-01.log", run_root
        ) in sealed_paths

    target = run_root / "stages" / stage / f"attempt-{tampered_attempt:03d}"
    (target / "command-01.log").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(orchestrator.CampaignError, match="completed artifacts changed"):
        orchestrator.is_stage_complete(run_root, stage)


def test_adopted_child_without_actual_command_attempt_fails_before_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_root = tmp_path / "missing-command-attempt-run"
    _write_campaign_manifest(run_root, "development")
    stage = orchestrator.STAGE_C1_COMMON
    child = run_root / "children" / stage / "attempt-001"
    _write_c1_fixture(child, _c1_manifest())
    monkeypatch.setattr(
        orchestrator,
        "run_logged",
        lambda *args, **kwargs: pytest.fail("completed C1 child was rerun"),
    )

    with pytest.raises(
        orchestrator.CampaignError,
        match="referenced command attempt directory is missing",
    ):
        orchestrator.execute_c1_stage(
            run_root,
            stage,
            evidence_stage="development_pilot",
            asset_root=orchestrator.DEFAULT_ASSET_ROOT,
            participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
            n_workers=0,
            planned_tiffs=251,
            planned_comparisons=232,
            selected_sets=19,
            profile="pilot",
            preset="common",
            expected_sets=orchestrator.C1_ALL_SETS,
        )
    assert not orchestrator.stage_complete_path(run_root, stage).exists()
    assert not orchestrator.stage_artifact_seal_path(run_root, stage).exists()


def test_final_summary_interpretation_names_the_execution_record(tmp_path: Path) -> None:
    run_root = tmp_path / "interpretation-run"
    manifest = _write_campaign_manifest(run_root, "preflight")
    _complete_preflight_stage_fixture(run_root)
    summary = orchestrator.finalize(run_root, manifest, "preflight")
    assert summary["evidence_interpretation"] == (
        "development-pilot execution record; not publication-final execution evidence"
    )


def test_final_summary_tamper_is_rejected_instead_of_returned(tmp_path: Path) -> None:
    run_root = tmp_path / "final-run"
    manifest = _write_campaign_manifest(run_root, "preflight")
    _complete_preflight_stage_fixture(run_root)
    summary = orchestrator.finalize(run_root, manifest, "preflight")
    assert summary["status"] == "complete"
    assert summary["official_challenge1_truth_inputs"]["all_4_valid"] is True
    final_path = orchestrator.final_summary_path(run_root)
    final = json.loads(final_path.read_text(encoding="utf-8"))
    final["official_groups"]["valid_inputs"] = 0
    final_path.write_text(json.dumps(final), encoding="utf-8")

    with pytest.raises(orchestrator.CampaignError, match="changed after it was sealed"):
        orchestrator.finalize(run_root, manifest, "preflight")


def test_final_summary_seal_binds_on_disk_start_manifest_identity(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "sealed-start-run"
    manifest = _write_campaign_manifest(run_root, "preflight")
    _complete_preflight_stage_fixture(run_root)
    orchestrator.finalize(run_root, manifest, "preflight")
    seal = json.loads(
        orchestrator.final_summary_seal_path(run_root).read_text(encoding="utf-8")
    )
    start_path = run_root / "run_manifest_start.json"
    assert seal["start_manifest"] == orchestrator.artifact_record(start_path, run_root)
    assert orchestrator.finalize(run_root, manifest, "preflight")["status"] == "complete"

    changed = json.loads(start_path.read_text(encoding="utf-8"))
    changed["python_version"] = "forged"
    start_path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(
        orchestrator.CampaignError,
        match="start manifest changed after it was sealed",
    ):
        orchestrator.finalize(run_root, changed, "preflight")


def test_final_summary_rejects_arbitrary_caller_start_manifest(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "caller-start-run"
    manifest = _write_campaign_manifest(run_root, "preflight")
    _complete_preflight_stage_fixture(run_root)
    forged = {**manifest, "asset_root": "C:/caller-supplied-forgery"}

    with pytest.raises(
        orchestrator.CampaignError,
        match="supplied campaign start manifest differs",
    ):
        orchestrator.finalize(run_root, forged, "preflight")
    assert not orchestrator.final_summary_path(run_root).exists()


def test_complete_c1_child_keeps_failures_in_denominator(tmp_path: Path) -> None:
    child = tmp_path / "children" / orchestrator.STAGE_C1_COMMON / "attempt-001"
    manifest = _c1_manifest()
    _write_c1_fixture(child, manifest)
    result = orchestrator.find_complete_c1_child(
        tmp_path,
        orchestrator.STAGE_C1_COMMON,
        evidence_stage="development_pilot",
        planned_tiffs=251,
        planned_comparisons=232,
        selected_sets=19,
        profile="pilot",
        preset="common",
        expected_sets=orchestrator.C1_ALL_SETS,
    )
    assert result is not None
    assert result[1]["completion"]["failure_job_count"] == 1


def test_complete_c1_child_requires_plan_and_execution_hash_chain(
    tmp_path: Path,
) -> None:
    child = tmp_path / "children" / orchestrator.STAGE_C1_COMMON / "attempt-001"
    manifest = _c1_manifest()
    _write_c1_fixture(child, manifest)
    plan_path = child / "challenge1_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["tampered_after_scoring"] = True
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    assert (
        orchestrator.find_complete_c1_child(
            tmp_path,
            orchestrator.STAGE_C1_COMMON,
            evidence_stage="development_pilot",
            planned_tiffs=251,
            planned_comparisons=232,
            selected_sets=19,
            profile="pilot",
            preset="common",
            expected_sets=orchestrator.C1_ALL_SETS,
        )
        is None
    )


def test_complete_c1_child_rejects_tampered_execution_index(
    tmp_path: Path,
) -> None:
    child = tmp_path / "children" / orchestrator.STAGE_C1_COMMON / "attempt-001"
    manifest = _c1_manifest()
    _write_c1_fixture(child, manifest)

    def find_child():
        return orchestrator.find_complete_c1_child(
            tmp_path,
            orchestrator.STAGE_C1_COMMON,
            evidence_stage="development_pilot",
            planned_tiffs=251,
            planned_comparisons=232,
            selected_sets=19,
            profile="pilot",
            preset="common",
            expected_sets=orchestrator.C1_ALL_SETS,
        )

    assert find_child() is not None
    execution_path = child / "execution_index.json"
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    execution["tampered_after_scoring"] = True
    execution_path.write_text(json.dumps(execution), encoding="utf-8")
    assert find_child() is None


def test_complete_c1_child_rejects_manifest_plan_settings_mismatch(
    tmp_path: Path,
) -> None:
    child = tmp_path / "children" / orchestrator.STAGE_C1_COMMON / "attempt-001"
    manifest = _c1_manifest()
    _write_c1_fixture(child, manifest)
    manifest_path = child / "run_manifest.json"
    changed = json.loads(manifest_path.read_text(encoding="utf-8"))
    changed["settings_by_set"]["sample8"] = {"reference_policy": "sequential"}
    manifest_path.write_text(json.dumps(changed), encoding="utf-8")

    assert (
        orchestrator.find_complete_c1_child(
            tmp_path,
            orchestrator.STAGE_C1_COMMON,
            evidence_stage="development_pilot",
            planned_tiffs=251,
            planned_comparisons=232,
            selected_sets=19,
            profile="pilot",
            preset="common",
            expected_sets=orchestrator.C1_ALL_SETS,
        )
        is None
    )


def test_publication_child_label_cannot_be_development(tmp_path: Path) -> None:
    child = tmp_path / "children" / orchestrator.STAGE_C1_COMMON / "attempt-001"
    manifest = _c1_manifest()
    _write_c1_fixture(child, manifest)
    assert (
        orchestrator.find_complete_c1_child(
            tmp_path,
            orchestrator.STAGE_C1_COMMON,
            evidence_stage="publication_final",
            planned_tiffs=251,
            planned_comparisons=232,
            selected_sets=19,
            profile="pilot",
            preset="common",
            expected_sets=orchestrator.C1_ALL_SETS,
        )
        is None
    )


def test_publication_c1_score_label_must_match_raw_label(tmp_path: Path) -> None:
    child = tmp_path / "children" / orchestrator.STAGE_C1_COMMON / "attempt-001"
    manifest = _c1_manifest("publication_final")
    _write_c1_fixture(child, manifest, score_stage="development_pilot")
    assert (
        orchestrator.find_complete_c1_child(
            tmp_path,
            orchestrator.STAGE_C1_COMMON,
            evidence_stage="publication_final",
            planned_tiffs=251,
            planned_comparisons=232,
            selected_sets=19,
            profile="pilot",
            preset="common",
            expected_sets=orchestrator.C1_ALL_SETS,
        )
        is None
    )


def test_complete_c2_child_requires_36_conditions_and_60_pairs(tmp_path: Path) -> None:
    child = tmp_path / "children" / orchestrator.STAGE_C2_GRID5 / "attempt-001"
    plan = _c2_plan()
    orchestrator.write_json_new(child / "campaign_plan.json", plan)
    summary = _c2_summary()
    plan_sha256 = orchestrator.sha256_file(child / "campaign_plan.json")
    summary["campaign_plan_sha256"] = plan_sha256
    orchestrator.write_json_new(child / "campaign_run_summary.json", summary)
    orchestrator.write_json_new(
        child / "challenge2_score_attempt-001.json",
        _c2_score(plan_sha256),
    )
    result = orchestrator.find_complete_c2_child(
        tmp_path,
        orchestrator.STAGE_C2_GRID5,
        evidence_stage="development_pilot",
    )
    assert result is not None
    assert len(result[1]["pair_records"]) == 60


def test_c2_score_schema_matches_scorer_and_rejects_legacy_v4() -> None:
    assert c2_scorer.SCORE_SCHEMA == orchestrator.C2_SCORE_SCHEMA
    assert orchestrator.C2_SCORE_SCHEMA == "shinari/idics-challenge2-score/5"
    plan = _c2_plan()
    summary = _c2_summary()
    plan_sha256 = "a" * 64
    summary["campaign_plan_sha256"] = plan_sha256
    current_score = _c2_score(plan_sha256)
    assert orchestrator.c2_score_point_contract_valid(
        plan,
        summary,
        current_score,
    )

    legacy_score = dict(current_score)
    legacy_score["schema"] = "shinari/idics-challenge2-score/4"
    assert not orchestrator.c2_score_point_contract_valid(
        plan,
        summary,
        legacy_score,
    )


def test_c2_point_support_contract_rejects_silently_shrunk_denominator() -> None:
    plan = _c2_plan()
    summary = _c2_summary()
    assert orchestrator.c2_point_support_contract_valid(plan, summary)
    accounting = summary["point_support_accounting"]
    accounting["nominal_roi_subset_point_count"] = accounting[
        "product_grid_point_count"
    ]
    accounting["preanalysis_image_edge_excluded_point_count"] = 0
    assert not orchestrator.c2_point_support_contract_valid(plan, summary)


def test_c2_contract_accepts_full_grid_with_postanalysis_invalid_counts() -> None:
    plan = _c2_plan(edge_columns=0)
    summary = _c2_summary()
    summary["point_support_accounting"] = dict(plan["point_support_accounting"])
    assert summary["point_support_accounting"] == {
        "counting_scope": "scored central row test scope",
        "nominal_roi_subset_point_count": 166_020,
        "product_grid_point_count": 166_020,
        "preanalysis_image_edge_excluded_point_count": 0,
        "exclusion_reason": "fixed test reason",
    }
    assert orchestrator.c2_point_support_contract_valid(plan, summary)

    summary["campaign_plan_sha256"] = "a" * 64
    score = {
        "schema": orchestrator.C2_SCORE_SCHEMA,
        "campaign_plan_sha256": "a" * 64,
        "denominators": {
            "planned_job_count": 36,
            "planned_pair_count": 60,
            "planned_point_count": 166_020,
            "nominal_roi_subset_point_count": 166_020,
            "product_grid_point_count": 166_020,
            "preanalysis_image_edge_excluded_point_count": 0,
        },
        "outcomes": {
            "valid_job_metric_count": 35,
            "failed_job_metric_count": 1,
            "valid_pair_metric_count": 59,
            "failed_pair_metric_count": 1,
            "valid_point_count": 165_900,
            "postanalysis_invalid_point_count": 120,
            "failed_point_count": 120,
        },
    }
    assert orchestrator.c2_score_point_contract_valid(plan, summary, score)


def test_complete_c2_raw_is_reusable_when_scoring_was_interrupted(tmp_path: Path) -> None:
    child = tmp_path / "children" / orchestrator.STAGE_C2_GRID5 / "attempt-001"
    plan = _c2_plan()
    orchestrator.write_json_new(child / "campaign_plan.json", plan)
    summary = _c2_summary()
    summary["campaign_plan_sha256"] = orchestrator.sha256_file(
        child / "campaign_plan.json"
    )
    orchestrator.write_json_new(child / "campaign_run_summary.json", summary)
    assert (
        orchestrator.find_complete_c2_child(
            tmp_path,
            orchestrator.STAGE_C2_GRID5,
            evidence_stage="development_pilot",
        )
        is None
    )
    raw = orchestrator.find_complete_c2_raw_child(
        tmp_path,
        orchestrator.STAGE_C2_GRID5,
        evidence_stage="development_pilot",
    )
    assert raw is not None and raw[0] == child


@pytest.mark.usefixtures("unchanged_git_state")
def test_completed_c2_stage_reaches_denominator_and_finalize(tmp_path: Path) -> None:
    start = _write_campaign_manifest(tmp_path, "development")
    child, _, _ = _complete_c2_stage_fixture(tmp_path)
    plan = json.loads((child / "campaign_plan.json").read_text(encoding="utf-8"))
    denominator = orchestrator.c2_denominator_summary(tmp_path)
    assert denominator["planned_conditions"] == 36
    assert denominator["accounted_conditions"] == 36
    assert denominator["planned_pairs"] == 60
    assert denominator["successful_pairs"] == 60
    assert denominator["unexecuted_pairs"] == 0
    point_support = denominator["point_support_accounting"]
    expected_product = sum(
        job["product_grid_point_count_per_pair"] * len(job["pairs"])
        for job in plan["jobs"]
    )
    expected_preexcluded = 166_020 - expected_product
    assert point_support["nominal_roi_subset_point_count"] == 166_020
    assert point_support["product_grid_point_count"] == expected_product
    assert (
        point_support["preanalysis_image_edge_excluded_point_count"]
        == expected_preexcluded
    )
    assert point_support["nominal_roi_subset_point_count"] == (
        point_support["product_grid_point_count"]
        + point_support["preanalysis_image_edge_excluded_point_count"]
    )

    final = orchestrator.finalize(tmp_path, start, "development")
    c2_final = final["challenge2_grid_five_rows"]
    assert c2_final["planned_pairs"] == 60
    assert c2_final["score_point_outcomes"] == {
        "valid_point_count": expected_product,
        "postanalysis_invalid_point_count": 0,
        "failed_point_count": expected_preexcluded,
        "identity": (
            "failed = preanalysis_image_edge_excluded + postanalysis_invalid"
        ),
    }
    assert final["official_groups"]["processed"] == 6
    assert final["status"] == "partial"


def test_development_campaign_rejects_changed_tracked_diff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start_git = {
        "head": "a" * 40,
        "head_readable": True,
        "status_readable": True,
        "clean_including_untracked": False,
        "status_porcelain": [" M tracked.py", "?? untracked.py"],
        "status_sha256": "1" * 64,
        "tracked_diff_readable": True,
        "tracked_diff_sha256": "2" * 64,
    }
    manifest = {
        "git": start_git,
        "source_files": orchestrator.file_records(orchestrator.source_paths()),
    }
    monkeypatch.setattr(orchestrator, "git_record", lambda: start_git)
    orchestrator.require_campaign_state_unchanged(
        manifest,
        context="test unchanged development state",
    )

    monkeypatch.setattr(
        orchestrator,
        "git_record",
        lambda: {**start_git, "tracked_diff_sha256": "3" * 64},
    )
    with pytest.raises(orchestrator.CampaignError, match="tracked Git diff differs"):
        orchestrator.require_campaign_state_unchanged(
            manifest,
            context="test changed development state",
        )


@pytest.mark.parametrize("unreadable_side", ("current", "starting"))
def test_development_campaign_rejects_unreadable_tracked_diff(
    monkeypatch: pytest.MonkeyPatch,
    unchanged_git_state: dict,
    unreadable_side: str,
) -> None:
    start_git = dict(unchanged_git_state)
    current_git = dict(unchanged_git_state)
    unreadable = current_git if unreadable_side == "current" else start_git
    unreadable.update(tracked_diff_readable=False, tracked_diff_sha256=None)
    manifest = {
        "git": start_git,
        "source_files": orchestrator.file_records(orchestrator.source_paths()),
    }
    monkeypatch.setattr(orchestrator, "git_record", lambda: current_git)
    with pytest.raises(
        orchestrator.CampaignError,
        match=unreadable_side + " tracked Git diff",
    ):
        orchestrator.require_campaign_state_unchanged(
            manifest, context="test unreadable development state"
        )


def test_output_root_cannot_overlap_official_inputs() -> None:
    with pytest.raises(orchestrator.CampaignError, match="separate"):
        orchestrator.require_output_separate_from_inputs(
            orchestrator.DEFAULT_ASSET_ROOT / "derived",
            orchestrator.DEFAULT_ASSET_ROOT,
            orchestrator.DEFAULT_PARTICIPANT_ROOT,
        )


def test_c1_denominator_summary_reports_unexecuted_separately(tmp_path: Path) -> None:
    stage = orchestrator.STAGE_C1_COMMON
    manifest = _c1_manifest()
    manifest["completion"]["success_job_count"] = 249
    _write_campaign_manifest(tmp_path, "development")
    # A partial snapshot cannot be committed as a completed stage. The
    # denominator helper can still describe an explicitly untrusted snapshot.
    with pytest.raises(orchestrator.CampaignError, match="contract"):
        _complete_c1_stage_fixture(tmp_path, stage, manifest=manifest)
    marker = orchestrator.stage_complete_path(tmp_path, stage)
    assert not marker.exists()
    pending = orchestrator.load_json(orchestrator.stage_artifact_seal_path(tmp_path, stage))["commit_record"]
    orchestrator.write_json_new(marker, pending)
    summary = orchestrator.c1_denominator_summary(tmp_path, stage, verify_seal=False)
    assert summary["successful_tiffs"] == 249
    assert summary["failed_tiffs"] == 1
    assert summary["unexecuted_tiffs"] == 1


def test_participant_summary_requires_all_54_sources(tmp_path: Path) -> None:
    _write_campaign_manifest(tmp_path, "development")
    _complete_participant_stage_fixture(tmp_path)
    summary = orchestrator.participant_denominator_summary(tmp_path)
    assert summary["input_and_parser_contract_complete"] is True
    assert summary["unaccounted_source_files"] == 0


def test_source_provenance_includes_product_runners_and_scorers() -> None:
    names = {path.name for path in orchestrator.source_paths()}
    assert "version.py" in names
    assert "dic_engine.py" in names
    assert "run_challenge1.py" in names
    assert "score_challenge1.py" in names
    assert "run_challenge2.py" in names
    assert "score_challenge2.py" in names
    assert "run_official_validation.py" in names
    assert "publication_readiness.json" not in names


def test_historical_challenge2_score_label_is_not_promoted() -> None:
    source = (SUITE_ROOT / "score_challenge2.py").read_text(encoding="utf-8")
    assert 'plan.get(\n            "evidence_stage"' in source
    assert '"development_pilot_not_publication_final"' in source


def test_challenge1_scorer_inherits_raw_evidence_label() -> None:
    source = (SUITE_ROOT / "score_challenge1.py").read_text(encoding="utf-8")
    assert 'start_manifest.get("evidence_stage", "development_pilot")' in source


def test_manifest_is_json_serializable() -> None:
    payload = orchestrator.dry_run_payload(
        "preflight",
        (orchestrator.STAGE_PREFLIGHT,),
        asset_root=orchestrator.DEFAULT_ASSET_ROOT,
        participant_root=orchestrator.DEFAULT_PARTICIPANT_ROOT,
        n_workers=0,
    )
    json.dumps(payload, ensure_ascii=False)


def _interrupted_sealed_c1(run_root, monkeypatch):
    start = _write_campaign_manifest(run_root, "development")
    marker = orchestrator.stage_complete_path(run_root, orchestrator.STAGE_C1_COMMON)
    writer = orchestrator.write_json_new
    def stop_at_commit(path, payload):
        if path == marker:
            raise OSError("simulated interruption before commit")
        return writer(path, payload)
    with monkeypatch.context() as patch:
        patch.setattr(orchestrator, "write_json_new", stop_at_commit)
        with pytest.raises(OSError, match="simulated interruption"):
            _complete_c1_stage_fixture(run_root)
    assert not marker.exists()
    seal = orchestrator.stage_artifact_seal_path(run_root, orchestrator.STAGE_C1_COMMON)
    return start, marker, seal, seal.read_bytes()


def test_seal_first_stage_resumes_only_its_original_commit_payload(tmp_path, monkeypatch):
    start, marker, seal, original_seal = _interrupted_sealed_c1(tmp_path, monkeypatch)
    pending = orchestrator.load_json(seal)["commit_record"]
    verified = orchestrator.verify_declared_completed_stages(tmp_path, "development", start)
    assert orchestrator.STAGE_C1_COMMON in verified
    assert orchestrator.load_json(marker) == pending
    assert seal.read_bytes() == original_seal
    assert orchestrator.is_stage_complete(tmp_path, orchestrator.STAGE_C1_COMMON)
    # Existing old-format seals still validate; absent old-format markers cannot be inferred.
    old = orchestrator.load_json(seal)
    old["schema"] = orchestrator.LEGACY_STAGE_ARTIFACT_SEAL_SCHEMA
    old.pop("commit_record")
    seal.write_text(json.dumps(old), encoding="utf-8")
    assert orchestrator.is_stage_complete(tmp_path, orchestrator.STAGE_C1_COMMON)


@pytest.mark.parametrize("failure", ["changed_during_checks", "cancelled", "write_failure", "legacy_seal"])
def test_pending_stage_never_commits_changed_cancelled_or_unsealed_evidence(tmp_path, monkeypatch, failure):
    start, marker, seal, original_seal = _interrupted_sealed_c1(tmp_path, monkeypatch)
    if failure == "changed_during_checks":
        semantic = orchestrator.verify_completed_stage_contract
        def mutate_after_semantic(*args, **kwargs):
            result = semantic(*args, **kwargs)
            raw = tmp_path / "children" / orchestrator.STAGE_C1_COMMON / "attempt-001/frames/fixture-frame.npz"
            raw.write_bytes(b"changed during verification")
            return result
        monkeypatch.setattr(orchestrator, "verify_completed_stage_contract", mutate_after_semantic)
        expected = orchestrator.CampaignError
    elif failure == "cancelled":
        def cancelled(*args, **kwargs):
            raise KeyboardInterrupt()
        monkeypatch.setattr(orchestrator, "verify_completed_stage_contract", cancelled)
        expected = KeyboardInterrupt
    elif failure == "write_failure":
        def fail_write(*args, **kwargs):
            raise OSError("commit write failed")
        monkeypatch.setattr(orchestrator, "write_json_new", fail_write)
        expected = OSError
    else:
        old = orchestrator.load_json(seal)
        old["schema"] = orchestrator.LEGACY_STAGE_ARTIFACT_SEAL_SCHEMA
        old.pop("commit_record")
        seal.write_text(json.dumps(old), encoding="utf-8")
        original_seal = seal.read_bytes()
        expected = orchestrator.CampaignError
    with pytest.raises(expected):
        orchestrator.verify_declared_completed_stages(tmp_path, "development", start)
    assert not marker.exists()
    assert seal.read_bytes() == original_seal


def test_seal_first_final_summary_recovers_without_resealing(tmp_path, monkeypatch):
    start = _write_campaign_manifest(tmp_path, "preflight")
    _complete_preflight_stage_fixture(tmp_path)
    final = orchestrator.final_summary_path(tmp_path)
    writer = orchestrator.write_json_new
    def fail_final_commit(path, payload):
        if path == final:
            raise OSError("final commit interrupted")
        return writer(path, payload)
    with monkeypatch.context() as patch:
        patch.setattr(orchestrator, "write_json_new", fail_final_commit)
        with pytest.raises(OSError, match="final commit interrupted"):
            orchestrator.finalize(tmp_path, start, "preflight")
    seal_path = orchestrator.final_summary_seal_path(tmp_path)
    original_seal = seal_path.read_bytes()
    assert not final.exists()
    expected = orchestrator.load_json(seal_path)["commit_record"]
    restored = orchestrator.finalize(tmp_path, start, "preflight")
    assert restored == expected == orchestrator.load_json(final)
    assert seal_path.read_bytes() == original_seal
    old = orchestrator.load_json(seal_path)
    old["schema"] = orchestrator.LEGACY_FINAL_SUMMARY_SEAL_SCHEMA
    old.pop("commit_record")
    seal_path.write_text(json.dumps(old), encoding="utf-8")
    assert orchestrator.verify_final_summary(tmp_path, start, "preflight") == expected


def test_child_contract_collector_preserves_return_and_short_circuit(tmp_path):
    child = tmp_path / "children" / orchestrator.STAGE_C1_COMMON / "attempt-001"
    manifest = _c1_manifest()
    manifest["schema"] = "invalid-schema"
    _write_c1_fixture(child, manifest)
    failures = []
    result = orchestrator.find_complete_c1_child(
        tmp_path, orchestrator.STAGE_C1_COMMON,
        evidence_stage="development_pilot", diagnostics=failures,
        **orchestrator._c1_stage_contract(orchestrator.STAGE_C1_COMMON))
    assert result is None
    assert len(failures) == 1 and "manifest.get('schema')" in failures[0]
    assert "campaign_plan" not in failures[0]


@pytest.mark.parametrize("failure", ["changed_during_checks", "cancelled", "write_failure", "legacy_seal"])
def test_pending_final_never_commits_invalid_or_unrecorded_evidence(tmp_path, monkeypatch, failure):
    start = _write_campaign_manifest(tmp_path, "preflight")
    _complete_preflight_stage_fixture(tmp_path)
    final = orchestrator.final_summary_path(tmp_path)
    writer = orchestrator.write_json_new
    def stop_final(path, payload):
        if path == final:
            raise OSError("interrupt final commit")
        return writer(path, payload)
    with monkeypatch.context() as patch:
        patch.setattr(orchestrator, "write_json_new", stop_final)
        with pytest.raises(OSError, match="interrupt final commit"):
            orchestrator.finalize(tmp_path, start, "preflight")
    seal_path = orchestrator.final_summary_seal_path(tmp_path)
    original_seal = seal_path.read_bytes()
    if failure == "changed_during_checks":
        verify = orchestrator.verify_declared_completed_stages
        def change_after_stage_verification(*args, **kwargs):
            result = verify(*args, **kwargs)
            stage_seal = orchestrator.stage_artifact_seal_path(tmp_path, orchestrator.STAGE_PREFLIGHT)
            stage_seal.write_bytes(stage_seal.read_bytes() + b" ")
            return result
        monkeypatch.setattr(orchestrator, "verify_declared_completed_stages", change_after_stage_verification)
        expected = orchestrator.CampaignError
    elif failure == "cancelled":
        def cancelled(*args, **kwargs):
            raise KeyboardInterrupt()
        monkeypatch.setattr(orchestrator, "verify_declared_completed_stages", cancelled)
        expected = KeyboardInterrupt
    elif failure == "write_failure":
        def failed_write(*args, **kwargs):
            raise OSError("write failed")
        monkeypatch.setattr(orchestrator, "write_json_new", failed_write)
        expected = OSError
    else:
        seal = orchestrator.load_json(seal_path)
        seal["schema"] = orchestrator.LEGACY_FINAL_SUMMARY_SEAL_SCHEMA
        seal.pop("commit_record")
        seal_path.write_text(json.dumps(seal), encoding="utf-8")
        original_seal = seal_path.read_bytes()
        expected = orchestrator.CampaignError
    with pytest.raises(expected):
        orchestrator.finalize(tmp_path, start, "preflight")
    assert not final.exists()
    assert seal_path.read_bytes() == original_seal


def test_c2_contract_collector_reports_observed_count_failure(tmp_path):
    child, _score, _raw = _write_complete_c2_child_fixture(tmp_path)
    path = child / "campaign_run_summary.json"
    summary = orchestrator.load_json(path)
    summary["planned_job_count"] = 35
    path.write_text(json.dumps(summary), encoding="utf-8")
    failures = []
    assert orchestrator.find_complete_c2_child(
        tmp_path, orchestrator.STAGE_C2_GRID5, evidence_stage="development_pilot",
        diagnostics=failures) is None
    assert len(failures) == 1 and "summary.get('planned_job_count') == 36" in failures[0]
