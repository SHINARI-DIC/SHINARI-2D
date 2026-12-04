#!/usr/bin/env python3
"""Run the fixed SHINARI evaluation procedure on the iDICs challenge datasets.

The procedure uses the frozen Challenge 1 protocol and Challenge 2 grid5
settings: five rows support strain differentiation, and the central row is
scored. Participant CSV reanalysis supplies descriptive reference metrics.
The orchestrator does not change analysis parameters from observed results.

Resume verifies completed stages and child outputs before reusing them.
Unfinished child analyses are retained and a new attempt is created. Local
completion and file-integrity checks do not constitute iDICs certification
or acceptance of measurement accuracy.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import challenge1_core as c1_core
import run_challenge1 as c1_runner
from challenge2_definition import ICGN_SHAPE as C2_ICGN_SHAPE
from challenge2_definition import planned_jobs as c2_planned_jobs


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
WORK_ROOT = HERE / "work"
DEFAULT_ASSET_ROOT = WORK_ROOT / "official_downloads"
DEFAULT_PARTICIPANT_ROOT = (
    DEFAULT_ASSET_ROOT / "challenge_2_participant_results" / "Results"
)
DEFAULT_RUNS_ROOT = WORK_ROOT / "runs"
PRODUCT_FULL_SUITE_SCRIPT = REPO_ROOT / "scripts" / "run_tests.ps1"

# Legacy Windows APIs generally allow 259 visible path characters before the
# terminating NUL.  Reserve another 12 characters so validation output stays
# usable by supporting tools that add a short suffix internally.
WINDOWS_SAFE_PATH_LIMIT = 247
PATH_BUDGET_PROCESS_ID = 4_294_967_295
PATH_BUDGET_TOKEN = "ffffffff"

SCHEMA = "shinari/idics-official-validation-orchestrator/1"
SUMMARY_SCHEMA = "shinari/idics-official-validation-summary/1"
LEGACY_STAGE_ARTIFACT_SEAL_SCHEMA = "shinari/idics-stage-artifact-seal/3"
STAGE_ARTIFACT_SEAL_SCHEMA = "shinari/idics-stage-artifact-seal/4"
LEGACY_FINAL_SUMMARY_SEAL_SCHEMA = "shinari/idics-final-summary-seal/2"
FINAL_SUMMARY_SEAL_SCHEMA = "shinari/idics-final-summary-seal/3"
FINAL_SUMMARY_NAME = "FINAL_SUMMARY.json"
FINAL_SUMMARY_SEAL_NAME = "FINAL_SUMMARY.seal.json"
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
ATTEMPT_DIR_RE = re.compile(r"^attempt-(\d{3})$")
C2_SCORE_ATTEMPT_RE = re.compile(r"^challenge2_score_attempt-(\d{3})\.json$")
EVIDENCE_STAGES = ("development_pilot", "publication_final")

STAGE_PREFLIGHT = "preflight"
STAGE_C1_COMMON = "c1-common-pilot"
STAGE_C1_CONDITION = "c1-condition-fit"
STAGE_C1_DENSITY = "c1-official-density"
STAGE_C2_GRID5 = "c2-grid5"
STAGE_PARTICIPANT = "participant-reference"
FULL_STAGE_ORDER = (
    STAGE_PREFLIGHT,
    STAGE_C1_COMMON,
    STAGE_C1_CONDITION,
    STAGE_C1_DENSITY,
    STAGE_C2_GRID5,
    STAGE_PARTICIPANT,
)

STAGE_LABELS = {
    STAGE_PREFLIGHT: "official input and test check",
    STAGE_C1_COMMON: "Challenge 1, common setting, all 19 series",
    STAGE_C1_CONDITION: "Challenge 1, condition-specific settings, 9 series",
    STAGE_C1_DENSITY: "Challenge 1, dense 5 px grid, Samples 14-16",
    STAGE_C2_GRID5: "Challenge 2, Stars 1-6 at six subset sizes",
    STAGE_PARTICIPANT: "Challenge 2, participant-result reference metrics",
}


def stage_display(stage: str) -> str:
    """Console heading: the stored stage ID plus a short plain-language label."""

    label = STAGE_LABELS.get(stage)
    return f"{stage} ({label})" if label else stage


CONDITION_FIT_SETS = (
    "sample3b",
    "sample8",
    "sample9",
    "sample10",
    "sample11",
    "sample11b",
    "sample12",
    "sample13",
    "sample17",
)
C1_ALL_SETS = (
    "sample1",
    "sample2",
    "sample3",
    "sample3b",
    "sample4",
    "sample5",
    "sample6",
    "sample7",
    "sample8",
    "sample9",
    "sample10",
    "sample11",
    "sample11b",
    "sample12",
    "sample13",
    "sample14",
    "sample15",
    "sample16",
    "sample17",
)
OFFICIAL_DENSITY_SETS = ("sample14", "sample15", "sample16")
C2_STARS = (1, 2, 3, 4, 5, 6)
C2_SUBSETS = (9, 19, 29, 39, 49, 59)
C2_PLAN_SCHEMA = "shinari/idics-challenge2-campaign-plan/3"
C2_DEFINITION_SCHEMA = "shinari/idics-challenge2-analysis-definition/4"
C2_SCORE_SCHEMA = "shinari/idics-challenge2-score/5"
C1_PLAN_SCHEMA = "shinari/idics-challenge-1-campaign-plan/3"
C1_RUN_SCHEMA = "shinari/idics-challenge-1-run/5"
C1_EXECUTION_INDEX_SCHEMA = "shinari/idics-challenge-1-execution-index/5"
C1_SCORE_SCHEMA = "shinari/idics-challenge-1-score/7"

PLANNED_DENOMINATORS = {
    "official_group_count": 25,
    "challenge1_group_count": 19,
    "challenge1_tiff_count": 251,
    "challenge1_comparison_count": 232,
    "challenge1_truth_input_count": 4,
    "challenge1_condition_fit_group_count": 9,
    "challenge1_condition_fit_tiff_count": 125,
    "challenge1_condition_fit_comparison_count": 116,
    "challenge1_official_density_group_count": 3,
    "challenge1_official_density_tiff_count": 24,
    "challenge1_official_density_comparison_count": 21,
    "challenge2_group_count": 6,
    "challenge2_condition_count": 36,
    "challenge2_image_pair_count": 60,
    "participant_source_file_count": 54,
}


class CampaignError(RuntimeError):
    """A reproducibility or stage-completion check failed."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_new(path: Path, value: Mapping[str, Any] | Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    # Keep the temporary basename short because deeply nested Windows run
    # roots can otherwise cross the legacy MAX_PATH boundary during rename.
    temporary = path.parent / f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Windows rename is atomic and refuses an existing destination.  On
        # POSIX rename would overwrite, so create an atomic hard link there.
        # The publication workflow is Windows-first, but both branches keep
        # the write-once contract.
        if os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise CampaignError(f"JSON object required: {path}")
    return value


def try_load_json(path: Path) -> dict[str, Any] | None:
    try:
        return load_json(path)
    except (OSError, UnicodeError, json.JSONDecodeError, CampaignError):
        return None


def relative_to_run(path: Path, run_root: Path) -> str:
    return str(path.resolve().relative_to(run_root.resolve())).replace("\\", "/")


def _official_c1_plan_for_path_budget() -> list[dict[str, Any]]:
    """Build all 251 official frame names without reading the large TIFFs."""

    catalog = c1_core.load_source_catalog(c1_core.CATALOG_PATH)
    sample16_count = int(c1_core.CASE_SPECS["sample16"].expected_tiffs)
    plan = c1_core.build_official_plan(catalog, [0.0] * sample16_count)
    if len(plan) != c1_core.EXPECTED_TIFF_COUNT:
        raise CampaignError(
            "Challenge 1 path planning did not contain all 251 official TIFFs"
        )
    return plan


def _path_budget_temporary_name() -> str:
    return f".tmp-{PATH_BUDGET_PROCESS_ID}-{PATH_BUDGET_TOKEN}"


def planned_output_path_candidates(
    run_root: Path,
    stages: Sequence[str],
) -> tuple[list[dict[str, Any]], int]:
    """Enumerate every known write target before creating a campaign root."""

    root = Path(os.path.abspath(os.fspath(run_root)))
    selected_stages = tuple(dict.fromkeys(str(stage) for stage in stages))
    unknown = sorted(set(selected_stages) - set(FULL_STAGE_ORDER))
    if unknown:
        raise CampaignError(f"unknown stages in output path planning: {unknown}")

    c1_plan = _official_c1_plan_for_path_budget()
    candidates: list[dict[str, Any]] = []

    def add(category: str, path: Path) -> None:
        absolute = Path(os.path.abspath(os.fspath(path)))
        try:
            relative = absolute.relative_to(root)
        except ValueError as exc:
            raise CampaignError(
                f"planned output path escapes the run root: {absolute}"
            ) from exc
        candidates.append(
            {
                "category": category,
                "path": str(absolute),
                "relative_path": str(relative).replace("\\", "/"),
                "path_chars": len(str(absolute)),
            }
        )

    for name in (
        "run_manifest_start.json",
        FINAL_SUMMARY_NAME,
        FINAL_SUMMARY_SEAL_NAME,
    ):
        add("root_record", root / name)
    add("orchestrator_temporary", root / _path_budget_temporary_name())

    c1_stage_sets: dict[str, set[str] | None] = {
        STAGE_C1_COMMON: None,
        STAGE_C1_CONDITION: set(CONDITION_FIT_SETS),
        STAGE_C1_DENSITY: set(OFFICIAL_DENSITY_SETS),
    }
    for stage in selected_stages:
        stage_root = root / "stages" / stage
        attempt_root = stage_root / "attempt-999"
        add("stage_completion", stage_root / "stage_complete.json")
        add("stage_seal", stage_root / "stage_artifact_seal.json")
        add("orchestrator_temporary", stage_root / _path_budget_temporary_name())
        for name in ("start.json", "completion.json"):
            add("stage_attempt_record", attempt_root / name)
        add("stage_log", attempt_root / "command-999.log")
        add(
            "orchestrator_temporary",
            attempt_root / _path_budget_temporary_name(),
        )

        if stage == STAGE_PREFLIGHT:
            add("preflight_record", attempt_root / "asset_report.json")
            add(
                "preflight_record",
                attempt_root / "product_full_suite_evidence.json",
            )
            continue

        child_root = root / "children" / stage / "attempt-999"
        if stage in c1_stage_sets:
            for name in (
                "challenge1_plan.json",
                "run_manifest_start.json",
                "execution_index.json",
                "score_summary.json",
                "run_manifest.json",
            ):
                add("challenge1_run_record", child_root / name)
            selected_sets = c1_stage_sets[stage]
            entries = [
                entry
                for entry in c1_plan
                if selected_sets is None or str(entry["set_name"]) in selected_sets
            ]
            for entry in entries:
                frame_plan = c1_runner._frame_plan(entry)
                profile_path = child_root / str(frame_plan["profile_json"])
                frame_path = child_root / str(frame_plan["frame_record_json"])
                raw_path = child_root / str(frame_plan["raw_npz"])
                add("challenge1_profile", profile_path)
                add("challenge1_frame_record", frame_path)
                add("challenge1_raw_final", raw_path)
                add(
                    "challenge1_raw_temporary",
                    c1_runner._raw_npz_temporary_path(
                        raw_path,
                        process_id=PATH_BUDGET_PROCESS_ID,
                        token=PATH_BUDGET_TOKEN,
                    ),
                )
            continue

        if stage == STAGE_C2_GRID5:
            for name in ("campaign_plan.json", "campaign_run_summary.json"):
                add("challenge2_run_record", child_root / name)
            add(
                "challenge2_score",
                child_root / "challenge2_score_attempt-999.json",
            )
            for job in c2_planned_jobs(C2_STARS, C2_SUBSETS, "grid5"):
                for pair in job["pairs"]:
                    pair_root = child_root / "raw" / str(job["job_id"]) / str(pair)
                    add("challenge2_raw", pair_root / "field.npz")
                    add("challenge2_raw", pair_root / "record.json")
            continue

        if stage == STAGE_PARTICIPANT:
            add(
                "participant_report",
                child_root / "participant_mei_summary.json",
            )

    return candidates, len(c1_plan)


def output_path_budget_report(
    run_root: Path,
    stages: Sequence[str],
) -> dict[str, Any]:
    candidates, catalog_tiff_count = planned_output_path_candidates(run_root, stages)
    if not candidates:
        raise CampaignError("output path planning produced no candidates")
    longest = max(
        candidates,
        key=lambda row: (int(row["path_chars"]), str(row["path"])),
    )
    category_maxima: dict[str, dict[str, Any]] = {}
    for row in candidates:
        category = str(row["category"])
        current = category_maxima.get(category)
        if current is None or (int(row["path_chars"]), str(row["path"])) > (
            int(current["path_chars"]),
            str(current["path"]),
        ):
            category_maxima[category] = dict(row)
    maximum = int(longest["path_chars"])
    return {
        "windows_safe_limit_chars": WINDOWS_SAFE_PATH_LIMIT,
        "max_path_chars": maximum,
        "within_limit": maximum <= WINDOWS_SAFE_PATH_LIMIT,
        "headroom_chars": WINDOWS_SAFE_PATH_LIMIT - maximum,
        "longest_candidate": dict(longest),
        "category_maxima": {
            key: category_maxima[key] for key in sorted(category_maxima)
        },
        "candidate_count": len(candidates),
        "challenge1_catalog_tiff_count": catalog_tiff_count,
        "run_root": str(Path(os.path.abspath(os.fspath(run_root)))),
        "run_root_chars": len(str(Path(os.path.abspath(os.fspath(run_root))))),
        "counting_rule": (
            "visible absolute path characters; 247 reserves 12 characters below "
            "the legacy Windows 259-character visible-path boundary"
        ),
    }


def require_output_path_budget_report(
    report: Mapping[str, Any],
) -> dict[str, Any]:
    if report["within_limit"] is not True:
        longest = report["longest_candidate"]
        raise CampaignError(
            "planned validation output exceeds the Windows-safe path limit before "
            f"analysis: maximum={report['max_path_chars']} chars, "
            f"limit={report['windows_safe_limit_chars']} chars, "
            f"longest={longest['path']}. Use a shorter --runs-root below "
            f"{WORK_ROOT.resolve()} and/or a shorter --run-id."
        )
    return dict(report)


def require_output_path_budget(
    run_root: Path,
    stages: Sequence[str],
) -> dict[str, Any]:
    return require_output_path_budget_report(
        output_path_budget_report(run_root, stages)
    )


def require_resume_output_path_budget(
    run_root: Path,
    mode: str,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Check resume path limits and compare reports saved in newer manifests."""

    current = require_output_path_budget(
        run_root,
        stage_order_for_mode(mode),
    )
    if "output_path_budget" not in manifest:
        # Campaigns created before the report was added remain resumable, but
        # still have to pass the complete current path-length gate.
        return current
    stored = manifest["output_path_budget"]
    if not isinstance(stored, Mapping) or canonical_json_sha256(
        stored
    ) != canonical_json_sha256(current):
        raise CampaignError(
            "stored output_path_budget in run_manifest_start.json differs from "
            "the current official catalog/output-path report; refusing to resume "
            "because the audited path contract changed"
        )
    return current


def require_below_work(path: Path, label: str, *, allow_work_root: bool = False) -> Path:
    resolved = path.resolve()
    work = WORK_ROOT.resolve()
    if resolved == work and allow_work_root:
        return resolved
    try:
        resolved.relative_to(work)
    except ValueError as exc:
        raise CampaignError(f"{label} must stay below {work}: {resolved}") from exc
    if resolved == work:
        raise CampaignError(f"{label} must not be the whole work directory")
    return resolved


def paths_overlap(first: Path, second: Path) -> bool:
    first = first.resolve()
    second = second.resolve()
    if first == second:
        return True
    for child, parent in ((first, second), (second, first)):
        try:
            child.relative_to(parent)
            return True
        except ValueError:
            pass
    return False


def require_output_separate_from_inputs(
    runs_root: Path, asset_root: Path, participant_root: Path
) -> None:
    if paths_overlap(runs_root, asset_root) or paths_overlap(runs_root, participant_root):
        raise CampaignError(
            "runs root must be separate from official ZIP and participant input trees"
        )


def git_command(*arguments: str) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            ["git", *arguments], cwd=REPO_ROOT, text=True, encoding="utf-8",
            errors="replace", stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            check=False,
        )
    except OSError as exc:
        raise CampaignError("Git is required; run from a Git checkout with Git installed.") from exc
    return completed.returncode, completed.stdout.rstrip("\r\n")



def git_record() -> dict[str, Any]:
    head_code, head = git_command("rev-parse", "HEAD")
    status_code, status = git_command(
        "status", "--porcelain=v1", "--untracked-files=all"
    )
    diff_code, tracked_diff = git_command("diff", "--binary", "HEAD", "--")
    return {
        "head": head if head_code == 0 else None,
        "head_readable": head_code == 0 and bool(head),
        "status_readable": status_code == 0,
        "clean_including_untracked": status_code == 0 and not status,
        "status_porcelain": status.splitlines() if status_code == 0 else None,
        "status_sha256": (
            hashlib.sha256(status.encode("utf-8")).hexdigest()
            if status_code == 0
            else None
        ),
        "tracked_diff_readable": diff_code == 0,
        "tracked_diff_sha256": (
            hashlib.sha256(tracked_diff.encode("utf-8")).hexdigest()
            if diff_code == 0
            else None
        ),
    }


def require_campaign_state_unchanged(
    start_manifest: Mapping[str, Any], *, context: str
) -> None:
    """Reject a long campaign if its starting revision or tracked diff changed."""

    start_git = start_manifest.get("git", {})
    current_git = git_record()
    reasons: list[str] = []
    if current_git.get("head") != start_git.get("head"):
        reasons.append("Git HEAD differs from campaign start")
    if current_git.get("tracked_diff_readable") is not True:
        reasons.append("current tracked Git diff is unreadable")
    if start_git.get("tracked_diff_readable") is not True:
        reasons.append("starting tracked Git diff was unreadable")
    if current_git.get("tracked_diff_sha256") != start_git.get(
        "tracked_diff_sha256"
    ):
        reasons.append("tracked Git diff differs from campaign start")
    current_files = records_as_hash_map(file_records(source_paths()))
    starting_files = records_as_hash_map(start_manifest.get("source_files", []))
    if current_files != starting_files:
        reasons.append("captured product or validation source hashes differ")
    if reasons:
        raise CampaignError(
            f"campaign state changed {context}: " + "; ".join(reasons)
        )


def product_version() -> str | None:
    path = REPO_ROOT / "src" / "version.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name) and target.id == "__version__"
            for target in node.targets
        ):
            return str(ast.literal_eval(node.value))
    return None


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_record() -> dict[str, Any]:
    return {
        "captured_utc": utc_now(),
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "PYTHONUTF8": os.environ.get("PYTHONUTF8"),
        "QT_QPA_PLATFORM": os.environ.get("QT_QPA_PLATFORM"),
        "shinari_version": product_version(),
        "numpy_version": package_version("numpy"),
        "scipy_version": package_version("scipy"),
        "opencv_version": package_version("opencv-python"),
        "tifffile_version": package_version("tifffile"),
        "pytest_version": package_version("pytest"),
    }


def source_paths() -> list[Path]:
    product = [
        REPO_ROOT / "src" / "version.py",
        REPO_ROOT / "src" / "core" / "dic_engine.py",
        REPO_ROOT / "src" / "core" / "progressive_dic.py",
        REPO_ROOT / "src" / "core" / "correction.py",
        PRODUCT_FULL_SUITE_SCRIPT,
    ]
    suite_names = (
        "source_catalog.json",
        "challenge1_protocol.json",
        "challenge1_core.py",
        "challenge2_definition.py",
        "verify_assets.py",
        "run_challenge1.py",
        "score_challenge1.py",
        "run_challenge2.py",
        "score_challenge2.py",
        "score_participant_results.py",
        "participant_mei_summary.json",
        "run_official_validation.py",
    )
    paths = product + [HERE / name for name in suite_names]
    return [path for path in paths if path.is_file()]


def file_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        resolved = path.resolve()
        records.append(
            {
                "path": str(resolved.relative_to(REPO_ROOT.resolve())).replace("\\", "/"),
                "bytes": resolved.stat().st_size,
                "sha256": sha256_file(resolved),
            }
        )
    return sorted(records, key=lambda item: item["path"])


def records_as_hash_map(records: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    return {str(item["path"]): str(item["sha256"]) for item in records}


def discover_test_files() -> list[Path]:
    root_tests = list(HERE.glob("test_*.py"))
    nested_tests = list((HERE / "tests").glob("test_*.py"))
    return sorted({path.resolve() for path in root_tests + nested_tests})


def validate_frozen_protocol() -> None:
    protocol = load_json(HERE / "challenge1_protocol.json")
    presets = protocol.get("analysis_presets", {})
    preset = presets.get("official_condition_fit_v1", {})
    overrides = preset.get("set_overrides", {})
    observed = tuple(sorted(str(name) for name in overrides))
    expected = tuple(sorted(CONDITION_FIT_SETS))
    if observed != expected:
        raise CampaignError(
            "official_condition_fit_v1 must contain exactly the frozen nine groups; "
            f"expected={expected}, observed={observed}"
        )


def evidence_stage_for_mode(mode: str) -> str:
    return "publication_final" if mode == "publication-final" else "development_pilot"


def stage_order_for_mode(mode: str) -> tuple[str, ...]:
    if mode == "preflight":
        return (STAGE_PREFLIGHT,)
    if mode in {"development", "publication-final"}:
        return FULL_STAGE_ORDER
    raise CampaignError(f"unknown campaign mode: {mode}")


def new_run_id(mode: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefixes = {
        "preflight": "pre",
        "development": "dev",
        "publication-final": "pub",
    }
    try:
        prefix = prefixes[mode]
    except KeyError as exc:
        raise CampaignError(f"unknown campaign mode: {mode}") from exc
    return f"idics-{prefix}-{stamp}"


def command_plan(
    stage: str,
    *,
    evidence_stage: str,
    asset_root: Path,
    participant_root: Path,
    run_root: Path,
    attempt: int,
    n_workers: int,
) -> list[list[str]]:
    python = str(Path(sys.executable).resolve())
    attempt_name = f"attempt-{attempt:03d}"
    child_parent = run_root / "children" / stage
    common_c1 = [
        python,
        "-B",
        str(HERE / "run_challenge1.py"),
        "--evidence-stage",
        evidence_stage,
        "--asset-root",
        str(asset_root),
        "--n-workers",
        str(n_workers),
        "--output-root",
        str(child_parent),
        "--run-id",
        attempt_name,
    ]
    if stage == STAGE_PREFLIGHT:
        commands = [
            [
                python,
                "-B",
                str(HERE / "verify_assets.py"),
                "--root",
                str(asset_root),
                "--json",
            ]
        ]
        if evidence_stage == "publication_final":
            commands.append(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(PRODUCT_FULL_SUITE_SCRIPT),
                    "-Full",
                ]
            )
        commands.extend(
            [
                python,
                "-B",
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                str(test),
                "-q",
            ]
            for test in discover_test_files()
        )
        return commands
    if stage == STAGE_C1_COMMON:
        return [common_c1 + ["--profile", "pilot", "--settings-preset", "common"]]
    if stage == STAGE_C1_CONDITION:
        return [
            common_c1
            + [
                "--profile",
                "full",
                "--settings-preset",
                "official_condition_fit_v1",
                "--sets",
                ",".join(CONDITION_FIT_SETS),
            ]
        ]
    if stage == STAGE_C1_DENSITY:
        return [
            common_c1
            + [
                "--profile",
                "full",
                "--settings-preset",
                "common",
                "--sets",
                ",".join(OFFICIAL_DENSITY_SETS),
            ]
        ]
    if stage == STAGE_C2_GRID5:
        child_run = child_parent / attempt_name
        return [
            [
                python,
                "-B",
                str(HERE / "run_challenge2.py"),
                "--evidence-stage",
                evidence_stage,
                "--asset-root",
                str(asset_root),
                "--runs-root",
                str(child_parent),
                "--run-id",
                attempt_name,
                "--stars",
                ",".join(map(str, C2_STARS)),
                "--subsets",
                ",".join(map(str, C2_SUBSETS)),
                "--strain-profile",
                "grid5",
                "--n-workers",
                str(n_workers),
            ],
            [
                python,
                "-B",
                str(HERE / "score_challenge2.py"),
                str(child_run),
                "--output",
                str(child_run / f"challenge2_score_{attempt_name}.json"),
            ],
        ]
    if stage == STAGE_PARTICIPANT:
        child_dir = child_parent / attempt_name
        return [
            [
                python,
                "-B",
                str(HERE / "score_participant_results.py"),
                "--results-root",
                str(participant_root),
                "--output",
                str(child_dir / "participant_mei_summary.json"),
            ]
        ]
    raise CampaignError(f"unknown stage: {stage}")


def publication_gate(record: Mapping[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not record.get("head_readable"):
        reasons.append("Git HEAD commit is not readable")
    if not record.get("status_readable"):
        reasons.append("Git status is not readable")
    elif not record.get("clean_including_untracked"):
        reasons.append("Git worktree contains tracked or untracked changes")
    return not reasons, reasons


def is_product_full_suite_command(command: Sequence[str]) -> bool:
    return bool(
        "-Full" in command
        and any(Path(item).name.lower() == "run_tests.ps1" for item in command)
    )


def build_product_full_suite_evidence(
    *,
    run_root: Path,
    command: Sequence[str],
    result: Mapping[str, Any],
    log_path: Path,
    start_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    stdout = str(result.get("stdout", ""))
    passed = sum(int(value) for value in re.findall(r"(\d+) passed", stdout))
    skipped = sum(int(value) for value in re.findall(r"(\d+) skipped", stdout))
    failed_nodes = sorted(set(re.findall(r"(?m)^FAILED\s+(\S+)", stdout)))
    process_match = re.search(
        r"合計:\s*(\d+)\s*実行プロセス\s*/\s*失敗\s*(\d+)\s*件",
        stdout,
    )
    process_count = int(process_match.group(1)) if process_match else None
    failed_process_count = (
        int(process_match.group(2))
        if process_match
        else (0 if int(result.get("return_code", 1)) == 0 else None)
    )
    final_git = git_record()
    final_files = file_records(source_paths())
    start_files = records_as_hash_map(start_manifest.get("source_files", []))
    end_files = records_as_hash_map(final_files)
    unchanged = start_files == end_files
    same_commit = final_git.get("head") == start_manifest.get("git", {}).get("head")
    success = bool(
        int(result.get("return_code", 1)) == 0
        and passed > 0
        and not failed_nodes
        and failed_process_count == 0
        and unchanged
        and same_commit
        and final_git.get("clean_including_untracked") is True
    )
    return {
        "schema": "shinari/product-full-suite-evidence/1",
        "completed_utc": utc_now(),
        "status": "passed" if success else "failed",
        "publication_final_gate_satisfied": success,
        "command": list(command),
        "return_code": int(result.get("return_code", 1)),
        "elapsed_seconds": float(result.get("elapsed_seconds", 0.0)),
        "test_process_count": process_count,
        "failed_process_count": failed_process_count,
        "passed_test_count": passed,
        "skipped_test_count": skipped,
        "failed_node_ids": failed_nodes,
        "git_at_completion": final_git,
        "source_files_at_completion": final_files,
        "source_files_unchanged_from_campaign_start": unchanged,
        "git_commit_unchanged_from_campaign_start": same_commit,
        "log": {
            "path": relative_to_run(log_path, run_root),
            "sha256": sha256_file(log_path),
        },
        "interpretation": (
            "publication-final analysis may start only when the standard SHINARI-2D "
            "full product suite passed on the same clean commit and captured source state"
        ),
    }


def require_product_full_suite_evidence(
    run_root: Path, start_manifest: Mapping[str, Any],
    *, pending_preflight_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if pending_preflight_record is None:
        if not is_stage_complete(run_root, STAGE_PREFLIGHT):
            raise CampaignError("publication-final requires a completed preflight stage")
        stage = load_json(stage_complete_path(run_root, STAGE_PREFLIGHT))
    else:
        stage = dict(pending_preflight_record)
    reference = stage.get("details", {}).get("product_full_suite_evidence")
    if not isinstance(reference, str) or not reference:
        raise CampaignError(
            "publication-final is blocked without product full-suite success evidence"
        )
    path = (run_root / reference).resolve()
    preflight_root = (run_root / "stages" / STAGE_PREFLIGHT).resolve()
    try:
        path.relative_to(preflight_root)
    except ValueError as exc:
        raise CampaignError("product full-suite evidence path escapes preflight") from exc
    evidence = load_json(path)
    log_record = evidence.get("log")
    log_path: Path | None = None
    log_hash_valid = False
    if isinstance(log_record, dict) and isinstance(log_record.get("path"), str):
        candidate = (run_root / str(log_record["path"])).resolve()
        try:
            candidate.relative_to(preflight_root)
        except ValueError:
            pass
        else:
            log_path = candidate
            log_hash_valid = bool(
                log_path.is_file()
                and sha256_file(log_path) == log_record.get("sha256")
            )
    current_files = records_as_hash_map(file_records(source_paths()))
    evidence_files = records_as_hash_map(
        evidence.get("source_files_at_completion", [])
    )
    start_files = records_as_hash_map(start_manifest.get("source_files", []))
    current_git = git_record()
    valid = bool(
        evidence.get("schema") == "shinari/product-full-suite-evidence/1"
        and evidence.get("publication_final_gate_satisfied") is True
        and evidence.get("status") == "passed"
        and evidence.get("return_code") == 0
        and int(evidence.get("passed_test_count", 0)) > 0
        and evidence.get("failed_node_ids") == []
        and evidence.get("failed_process_count") == 0
        and evidence.get("source_files_unchanged_from_campaign_start") is True
        and evidence.get("git_commit_unchanged_from_campaign_start") is True
        and evidence.get("git_at_completion", {}).get("head")
        == start_manifest.get("git", {}).get("head")
        and current_git.get("head") == start_manifest.get("git", {}).get("head")
        and current_git.get("clean_including_untracked") is True
        and evidence_files == start_files == current_files
        and log_path is not None
        and log_hash_valid
    )
    if not valid:
        raise CampaignError(
            "publication-final product full-suite evidence is missing, stale, or invalid"
        )
    return evidence


def expected_product_python() -> Path | None:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        return None
    return Path(local_app_data) / "SHINARI-2D" / "venv" / "Scripts" / "python.exe"


def require_product_python() -> None:
    expected = expected_product_python()
    if expected is None or not expected.is_file():
        raise CampaignError("the SHINARI-2D product Python environment was not found")
    if Path(sys.executable).resolve() != expected.resolve():
        raise CampaignError(
            "run this campaign with the SHINARI-2D product Python: " + str(expected)
        )


def run_logged(
    command: Sequence[str], log_path: Path, *, echo: bool = True
) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    captured: list[str] = []
    with log_path.open("x", encoding="utf-8", newline="\n") as log:
        process = subprocess.Popen(
            list(command),
            cwd=REPO_ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "PYTHONUTF8": "1",
                "QT_QPA_PLATFORM": "offscreen",
            },
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                captured.append(line)
                log.write(line)
                log.flush()
                if echo:
                    print(line, end="", flush=True)
            return_code = process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        finally:
            process.stdout.close()
    return {
        "command": list(command),
        "return_code": return_code,
        "elapsed_seconds": time.perf_counter() - started,
        "stdout": "".join(captured),
    }


def attempt_numbers(run_root: Path, stage: str) -> set[int]:
    numbers: set[int] = set()
    for parent in (run_root / "stages" / stage, run_root / "children" / stage):
        if not parent.is_dir():
            continue
        for path in parent.glob("attempt-*"):
            match = ATTEMPT_DIR_RE.fullmatch(path.name)
            if match:
                numbers.add(int(match.group(1)))
    return numbers


def next_attempt(run_root: Path, stage: str) -> int:
    observed = attempt_numbers(run_root, stage)
    return max(observed, default=0) + 1


def direct_attempt_number(path: Path, parent: Path, label: str) -> int:
    """Return an attempt number only for an exact direct attempt-* child."""

    resolved = path.resolve()
    if resolved.parent != parent.resolve():
        raise CampaignError(f"{label} is not a direct child of its expected directory")
    match = ATTEMPT_DIR_RE.fullmatch(resolved.name)
    if match is None:
        raise CampaignError(f"{label} does not use an attempt-NNN directory name")
    attempt = int(match.group(1))
    if attempt <= 0:
        raise CampaignError(f"{label} attempt number must be positive")
    return attempt


def c1_child_attempt_number(run_root: Path, stage: str, child: Path) -> int:
    return direct_attempt_number(
        child,
        run_root / "children" / stage,
        f"{stage} completed child",
    )


def c2_contributing_attempt_numbers(
    run_root: Path,
    stage: str,
    child: Path,
    score_path: Path,
) -> list[int]:
    raw_attempt = direct_attempt_number(
        child,
        run_root / "children" / stage,
        "Challenge 2 raw child",
    )
    if score_path.resolve().parent != child.resolve():
        raise CampaignError("Challenge 2 score is outside its raw child directory")
    match = C2_SCORE_ATTEMPT_RE.fullmatch(score_path.name)
    if match is None:
        raise CampaignError("Challenge 2 score does not identify its command attempt")
    score_attempt = int(match.group(1))
    if score_attempt < raw_attempt:
        raise CampaignError("Challenge 2 score attempt predates its raw child attempt")
    return sorted({raw_attempt, score_attempt})


def normalize_command_attempt_numbers(
    values: Sequence[int],
    *,
    completion_attempt: int,
    stage: str,
) -> list[int]:
    numbers: list[int] = []
    for value in values:
        if isinstance(value, bool):
            raise CampaignError(f"{stage} command attempt number is invalid")
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise CampaignError(f"{stage} command attempt number is invalid") from exc
        if number <= 0 or number > 999:
            raise CampaignError(f"{stage} command attempt number is out of range")
        numbers.append(number)
    if not numbers or len(set(numbers)) != len(numbers):
        raise CampaignError(f"{stage} command attempts are empty or duplicated")
    numbers = sorted(numbers)
    if completion_attempt != numbers[-1]:
        raise CampaignError(
            f"{stage} completion attempt must name its latest contributing command"
        )
    return numbers


def require_stage_attempt_evidence(
    run_root: Path,
    stage: str,
    attempts: Sequence[int],
    roles: Mapping[int, str],
) -> tuple[list[Path], list[dict[str, Any]]]:
    """Require command plan, completion record, and logs for every attempt."""

    roots: list[Path] = []
    evidence: list[dict[str, Any]] = []
    for attempt in attempts:
        role = roles.get(attempt)
        if not isinstance(role, str) or not role:
            raise CampaignError(f"{stage} command attempt role is missing")
        root = run_root / "stages" / stage / f"attempt-{attempt:03d}"
        if not root.is_dir():
            raise CampaignError(
                f"{stage} referenced command attempt directory is missing: {root}"
            )
        start = try_load_json(root / "start.json")
        if start is None:
            raise CampaignError(f"{stage} command attempt lacks its start record: {root}")
        commands = start.get("commands")
        if not isinstance(commands, list) or not commands:
            raise CampaignError(f"{stage} command attempt has no planned commands: {root}")
        observed_logs = sorted(root.glob("command-*.log"))
        if not observed_logs:
            raise CampaignError(f"{stage} command attempt has no command log: {root}")
        expected_log_names = [
            f"command-{index:02d}.log"
            for index in range(1, len(observed_logs) + 1)
        ]
        if (
            [path.name for path in observed_logs] != expected_log_names
            or len(observed_logs) > len(commands)
        ):
            raise CampaignError(
                f"{stage} command logs are noncontiguous or exceed the command plan"
            )

        completion_path = root / "completion.json"
        completion = try_load_json(completion_path)
        if completion_path.exists() and completion is None:
            raise CampaignError(
                f"{stage} command completion record is unreadable: {root}"
            )
        if completion is None:
            challenge2_raw_interruption = (
                role == "challenge2_raw_child_generation"
                and attempt != attempts[-1]
            )
            challenge1_child_interruption = (
                role == "challenge1_child_generation"
                and stage in {STAGE_C1_COMMON, STAGE_C1_CONDITION, STAGE_C1_DENSITY}
                and len(attempts) == 1
                and len(observed_logs) == len(commands)
            )
            if not (challenge2_raw_interruption or challenge1_child_interruption):
                raise CampaignError(
                    f"{stage} command attempt lacks its completion record: {root}"
                )
            evidence.append(
                {
                    "attempt": attempt,
                    "role": role,
                    "completion_state": "interrupted_without_completion_record",
                    "completion_record_present": False,
                    "planned_command_count": len(commands),
                    "executed_command_count": len(observed_logs),
                    "sealed_command_log_count": len(observed_logs),
                    "adopted_contribution": True,
                }
            )
            roots.append(root.resolve())
            continue
        executed = completion.get("commands")
        if not isinstance(executed, list):
            command = completion.get("command")
            executed = [command] if isinstance(command, dict) else []
        status = completion.get("status")
        if status not in {"passed", "failed"} or not executed:
            raise CampaignError(f"{stage} command completion record is invalid: {root}")
        if attempt == attempts[-1] and status != "passed":
            raise CampaignError(f"{stage} latest contributing command did not pass")
        if len(executed) > len(commands) or (
            status == "passed" and len(executed) != len(commands)
        ):
            raise CampaignError(f"{stage} command accounting differs: {root}")
        if len(observed_logs) != len(executed):
            raise CampaignError(
                f"{stage} executed command logs differ from attempt {attempt}"
            )
        evidence.append(
            {
                "attempt": attempt,
                "role": role,
                "completion_state": status,
                "completion_record_present": True,
                "planned_command_count": len(commands),
                "executed_command_count": len(executed),
                "sealed_command_log_count": len(observed_logs),
                "adopted_contribution": len(attempts) > 1,
            }
        )
        roots.append(root.resolve())
    return roots, evidence


def require_adopted_attempt_child_alignment(
    run_root: Path,
    stage: str,
    attempts: Sequence[int],
    roles: Mapping[int, str],
    child: Path | None,
) -> None:
    """Require the command attempts adopted after an interruption to match the child run they produced."""

    challenge1_attempts = [
        attempt
        for attempt in attempts
        if roles.get(attempt) == "challenge1_child_generation"
    ]
    if challenge1_attempts:
        if (
            stage not in {STAGE_C1_COMMON, STAGE_C1_CONDITION, STAGE_C1_DENSITY}
            or len(attempts) != 1
            or len(challenge1_attempts) != 1
            or child is None
            or c1_child_attempt_number(run_root, stage, child)
            != challenge1_attempts[0]
        ):
            raise CampaignError(
                f"{stage} Challenge 1 command attempt does not match its child"
            )

    challenge2_raw_attempts = [
        attempt
        for attempt in attempts
        if roles.get(attempt) == "challenge2_raw_child_generation"
    ]
    if challenge2_raw_attempts:
        if (
            stage != STAGE_C2_GRID5
            or len(challenge2_raw_attempts) != 1
            or child is None
            or direct_attempt_number(
                child,
                run_root / "children" / stage,
                "Challenge 2 raw child",
            )
            != challenge2_raw_attempts[0]
        ):
            raise CampaignError(
                "Challenge 2 raw command attempt does not match its child"
            )


def stage_complete_path(run_root: Path, stage: str) -> Path:
    return run_root / "stages" / stage / "stage_complete.json"


def stage_artifact_seal_path(run_root: Path, stage: str) -> Path:
    return run_root / "stages" / stage / "stage_artifact_seal.json"


def final_summary_path(run_root: Path) -> Path:
    return run_root / FINAL_SUMMARY_NAME


def final_summary_seal_path(run_root: Path) -> Path:
    return run_root / FINAL_SUMMARY_SEAL_NAME


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resolve_run_artifact(run_root: Path, relative_path: str, label: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path:
        raise CampaignError(f"{label} path is missing")
    candidate = (run_root / relative_path).resolve()
    try:
        candidate.relative_to(run_root.resolve())
    except ValueError as exc:
        raise CampaignError(f"{label} path escapes the write-once run root") from exc
    return candidate


def require_artifact_below(path: Path, parent: Path, label: str) -> Path:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError as exc:
        raise CampaignError(f"{label} is outside its sealed artifact directory") from exc
    return path.resolve()


def artifact_record(path: Path, run_root: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CampaignError(f"critical artifact is missing: {path}")
    try:
        size = path.stat().st_size
        digest = sha256_file(path)
    except OSError as exc:
        raise CampaignError(f"critical artifact cannot be read: {path}") from exc
    return {
        "path": relative_to_run(path, run_root),
        "bytes": int(size),
        "sha256": digest,
    }


def _json_artifact_record(path: Path, payload: Mapping[str, Any], run_root: Path) -> dict[str, Any]:
    """Record the exact bytes write_json_new will atomically publish."""
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return {"path": relative_to_run(path, run_root), "bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest()}


def authenticated_start_manifest(
    run_root: Path,
    *,
    supplied_manifest: Mapping[str, Any] | None = None,
    sealed_record: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the start record and compare its file identity with supplied records."""

    path = run_root / "run_manifest_start.json"
    if not path.is_file():
        raise CampaignError("campaign start manifest is missing")
    current_record = artifact_record(path, run_root)
    if sealed_record is not None and dict(sealed_record) != current_record:
        raise CampaignError("campaign start manifest changed after it was sealed")
    try:
        manifest = load_json(path)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CampaignError("campaign start manifest cannot be read") from exc
    if supplied_manifest is not None and dict(supplied_manifest) != manifest:
        raise CampaignError(
            "supplied campaign start manifest differs from the on-disk record"
        )
    return manifest, current_record


def _stage_child_path(
    run_root: Path, stage_record: Mapping[str, Any]
) -> Path | None:
    child = stage_record.get("child")
    if child is None:
        return None
    if not isinstance(child, str) or not child:
        raise CampaignError("completed stage child path is invalid")
    path = resolve_run_artifact(run_root, child, "completed stage child")
    if not path.is_dir():
        raise CampaignError(f"completed stage child directory is missing: {path}")
    return path


def _stage_critical_roots(
    run_root: Path,
    stage: str,
    stage_record: Mapping[str, Any],
) -> list[Path]:
    try:
        attempt = int(stage_record["attempt"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CampaignError(f"{stage} completion attempt is invalid") from exc
    if attempt <= 0:
        raise CampaignError(f"{stage} completion attempt must be positive")
    raw_attempts = stage_record.get("command_attempts")
    if not isinstance(raw_attempts, list):
        raise CampaignError(f"{stage} completion lacks its command attempt inventory")
    command_attempts = normalize_command_attempt_numbers(
        raw_attempts,
        completion_attempt=attempt,
        stage=stage,
    )
    saved_evidence = stage_record.get("command_attempt_evidence")
    if not isinstance(saved_evidence, list) or not all(
        isinstance(row, dict) for row in saved_evidence
    ):
        raise CampaignError(f"{stage} completion lacks command-attempt evidence")
    try:
        roles = {int(row["attempt"]): str(row["role"]) for row in saved_evidence}
    except (KeyError, TypeError, ValueError) as exc:
        raise CampaignError(f"{stage} command-attempt evidence is invalid") from exc
    if set(roles) != set(command_attempts) or any(not role for role in roles.values()):
        raise CampaignError(f"{stage} command-attempt evidence differs")
    child = _stage_child_path(run_root, stage_record)
    require_adopted_attempt_child_alignment(
        run_root,
        stage,
        command_attempts,
        roles,
        child,
    )
    roots, current_evidence = require_stage_attempt_evidence(
        run_root,
        stage,
        command_attempts,
        roles,
    )
    if saved_evidence != current_evidence:
        raise CampaignError(f"{stage} command-attempt evidence changed")
    if child is not None:
        roots.append(child.resolve())
    return roots


def _require_stage_artifacts(
    run_root: Path,
    stage: str,
    stage_record: Mapping[str, Any],
) -> None:
    """Require the named core files before an artifact inventory is sealed."""

    details = stage_record.get("details")
    if not isinstance(details, dict):
        raise CampaignError(f"{stage} completion details are missing")
    if stage == STAGE_PREFLIGHT:
        attempt_roots = _stage_critical_roots(run_root, stage, stage_record)
        if len(attempt_roots) != 1:
            raise CampaignError("preflight completed attempt directory is missing")
        attempt_root = attempt_roots[0]
        report = require_artifact_below(
            resolve_run_artifact(
                run_root, str(details.get("asset_report") or ""), "preflight report"
            ),
            attempt_root,
            "preflight report",
        )
        if not report.is_file():
            raise CampaignError("preflight asset report is missing")
        evidence = details.get("product_full_suite_evidence")
        if evidence is not None:
            evidence_path = require_artifact_below(
                resolve_run_artifact(
                    run_root, str(evidence), "product full-suite evidence"
                ),
                attempt_root,
                "product full-suite evidence",
            )
            if not evidence_path.is_file():
                raise CampaignError("product full-suite evidence is missing")
        return

    child = _stage_child_path(run_root, stage_record)
    if child is None:
        raise CampaignError(f"{stage} completed without a child artifact directory")
    required: list[Path]
    if stage in {STAGE_C1_COMMON, STAGE_C1_CONDITION, STAGE_C1_DENSITY}:
        manifest_path = child / "run_manifest.json"
        if not manifest_path.is_file():
            raise CampaignError(f"{stage} run manifest is missing")
        manifest = load_json(manifest_path)
        score_name = manifest.get("completion", {}).get("score_summary")
        if not isinstance(score_name, str) or not score_name:
            raise CampaignError(f"{stage} score reference is missing")
        score_path = require_artifact_below(
            (child / score_name).resolve(), child, f"{stage} score"
        )
        required = [
            child / "challenge1_plan.json",
            child / "run_manifest_start.json",
            child / "execution_index.json",
            score_path,
            manifest_path,
        ]
    elif stage == STAGE_C2_GRID5:
        score_reference = details.get("score")
        if not isinstance(score_reference, str) or not score_reference:
            raise CampaignError("Challenge 2 sealed score reference is missing")
        score_path = require_artifact_below(
            resolve_run_artifact(run_root, score_reference, "Challenge 2 score"),
            child,
            "Challenge 2 score",
        )
        required = [
            child / "campaign_plan.json",
            child / "campaign_run_summary.json",
            score_path,
        ]
    elif stage == STAGE_PARTICIPANT:
        report_reference = details.get("report")
        if not isinstance(report_reference, str) or not report_reference:
            raise CampaignError("participant report reference is missing")
        report_path = require_artifact_below(
            resolve_run_artifact(run_root, report_reference, "participant report"),
            child,
            "participant report",
        )
        required = [report_path]
    else:
        raise CampaignError(f"unknown completed stage cannot be sealed: {stage}")
    for path in required:
        if not path.is_file():
            raise CampaignError(f"{stage} critical artifact is missing: {path}")


def stage_critical_artifacts(
    run_root: Path,
    stage: str,
    stage_record: Mapping[str, Any],
) -> tuple[list[Path], list[str]]:
    _require_stage_artifacts(run_root, stage, stage_record)
    roots = _stage_critical_roots(run_root, stage, stage_record)
    start_manifest_path = run_root / "run_manifest_start.json"
    if not start_manifest_path.is_file():
        raise CampaignError("campaign start manifest is missing before stage sealing")
    paths: set[Path] = {
        stage_complete_path(run_root, stage).resolve(),
        start_manifest_path.resolve(),
    }
    for root in roots:
        for candidate in root.rglob("*"):
            if not candidate.is_file():
                continue
            resolved = candidate.resolve()
            try:
                resolved.relative_to(run_root.resolve())
            except ValueError as exc:
                raise CampaignError(
                    f"{stage} critical artifact escapes the run root: {candidate}"
                ) from exc
            paths.add(resolved)
    return (
        sorted(paths, key=lambda path: relative_to_run(path, run_root)),
        sorted(relative_to_run(root, run_root) for root in roots),
    )


def _write_stage_artifact_seal(
    run_root: Path, stage: str, *, completion_payload: Mapping[str, Any] | None = None,
) -> Path:
    completion_path = stage_complete_path(run_root, stage)
    stage_record = dict(completion_payload) if completion_payload is not None else load_json(completion_path)
    paths, roots = stage_critical_artifacts(run_root, stage, stage_record)
    records = [
        _json_artifact_record(path, stage_record, run_root)
        if path == completion_path.resolve() and completion_payload is not None
        else artifact_record(path, run_root)
        for path in paths
    ]
    payload = {
        "schema": STAGE_ARTIFACT_SEAL_SCHEMA,
        "commit_record": stage_record,
        "stage": stage,
        "evidence_stage": stage_record.get("evidence_stage"),
        "created_utc": utc_now(),
        "inventory_policy": (
            "every regular file below every contributing command-attempt root and the "
            "selected child root, plus stage_complete.json and the root "
            "run_manifest_start.json; verification fails if a file is missing, "
            "changed, or added"
        ),
        "critical_roots": roots,
        "artifact_count": len(records),
        "artifacts_sha256": canonical_json_sha256(records),
        "artifacts": records,
    }
    path = stage_artifact_seal_path(run_root, stage)
    write_json_new(path, payload)
    return path


def verify_stage_artifact_seal(run_root: Path, stage: str) -> dict[str, Any]:
    completion_path = stage_complete_path(run_root, stage)
    seal_path = stage_artifact_seal_path(run_root, stage)
    if not seal_path.is_file():
        raise CampaignError(f"{stage} completed-stage artifact seal is missing")
    seal = load_json(seal_path)
    if seal.get("schema") not in {STAGE_ARTIFACT_SEAL_SCHEMA, LEGACY_STAGE_ARTIFACT_SEAL_SCHEMA}:
        raise CampaignError(f"{stage} artifact seal schema differs")
    pending = not completion_path.is_file()
    if pending:
        if seal.get("schema") != STAGE_ARTIFACT_SEAL_SCHEMA or not isinstance(seal.get("commit_record"), dict):
            raise CampaignError(f"{stage} completion record is missing")
        stage_record = seal["commit_record"]
    else:
        stage_record = load_json(completion_path)
    if seal.get("stage") != stage:
        raise CampaignError(f"{stage} artifact seal names a different stage")
    if seal.get("evidence_stage") != stage_record.get("evidence_stage"):
        raise CampaignError(f"{stage} artifact seal evidence label differs")
    saved = seal.get("artifacts")
    if not isinstance(saved, list) or not all(isinstance(row, dict) for row in saved):
        raise CampaignError(f"{stage} artifact seal inventory is invalid")
    saved_paths = [row.get("path") for row in saved]
    if (
        any(not isinstance(path, str) or not path for path in saved_paths)
        or len(set(saved_paths)) != len(saved_paths)
        or saved_paths != sorted(saved_paths)
    ):
        raise CampaignError(f"{stage} artifact seal paths are invalid")
    current_paths, current_roots = stage_critical_artifacts(
        run_root, stage, stage_record
    )
    current = [
        _json_artifact_record(path, stage_record, run_root)
        if pending and path == completion_path.resolve()
        else artifact_record(path, run_root)
        for path in current_paths
    ]
    if seal.get("critical_roots") != current_roots:
        raise CampaignError(f"{stage} critical artifact roots changed after completion")
    if int(seal.get("artifact_count", -1)) != len(saved):
        raise CampaignError(f"{stage} artifact seal count differs")
    if seal.get("artifacts_sha256") != canonical_json_sha256(saved):
        raise CampaignError(f"{stage} artifact seal inventory digest differs")
    if saved != current:
        raise CampaignError(
            f"{stage} completed artifacts changed, are missing, or gained an extra file"
        )
    return seal


def is_stage_complete(run_root: Path, stage: str) -> bool:
    path = stage_complete_path(run_root, stage)
    if not path.is_file():
        return False
    payload = try_load_json(path)
    if payload is None:
        raise CampaignError(f"{stage} completion record is unreadable")
    if payload.get("status") != "pipeline_complete":
        raise CampaignError(f"{stage} completion record has an invalid status")
    verify_stage_artifact_seal(run_root, stage)
    return True


def c1_coverage_contract_valid(coverage: Any) -> bool:
    if not isinstance(coverage, dict):
        return False
    try:
        nominal = int(coverage["nominal_requested_subset_point_count"])
        product_grid = int(coverage["product_subset_point_count"])
        preexcluded = int(coverage["image_edge_preexcluded_subset_point_count"])
        product_invalid = int(coverage["product_invalid_subset_point_count"])
        finite = int(coverage["finite_subset_point_count"])
        unavailable = int(coverage["unavailable_subset_point_count"])
    except (KeyError, TypeError, ValueError):
        return False
    return bool(
        nominal >= 0
        and product_grid >= 0
        and finite >= 0
        and nominal == product_grid + preexcluded
        and product_grid == finite + product_invalid
        and unavailable == preexcluded + product_invalid
        and nominal == finite + unavailable
    )


def c1_execution_coverage_matches(
    execution_index: Mapping[str, Any], coverage: Any
) -> bool:
    """Compare the index's top-level coverage fields with a coverage object."""

    if not c1_coverage_contract_valid(execution_index):
        return False
    if not c1_coverage_contract_valid(coverage):
        return False
    keys = (
        "nominal_requested_subset_point_count",
        "product_subset_point_count",
        "image_edge_preexcluded_subset_point_count",
        "product_invalid_subset_point_count",
        "finite_subset_point_count",
        "unavailable_subset_point_count",
    )
    return all(execution_index.get(key) == coverage.get(key) for key in keys)


def _contract_checks_pass(
    checks: Sequence[tuple[str, Callable[[], bool]]],
    diagnostics: list[str] | None, child: Path,
) -> bool:
    """Run the checks in order, stop at the first failure, and record its name in ``diagnostics``."""
    for name, check in checks:
        if not check():
            if diagnostics is not None:
                diagnostics.append(f"{child.name}: {name}")
            return False
    return True


def find_complete_c1_child(
    run_root: Path,
    stage: str,
    *,
    evidence_stage: str,
    planned_tiffs: int,
    planned_comparisons: int,
    selected_sets: int,
    profile: str,
    preset: str,
    expected_sets: Sequence[str],
    diagnostics: list[str] | None = None,
) -> tuple[Path, dict[str, Any]] | None:
    parent = run_root / "children" / stage
    for child in sorted(parent.glob("attempt-*"), reverse=True):
        manifest_path = child / "run_manifest.json"
        if not manifest_path.is_file():
            if diagnostics is not None:
                diagnostics.append(f"{child.name}: run manifest missing")
            continue
        manifest = try_load_json(manifest_path)
        if manifest is None:
            if diagnostics is not None:
                diagnostics.append(f"{child.name}: run manifest unreadable")
            continue
        completion = manifest.get("completion", {})
        counts = manifest.get("counts", {})
        plan_name = manifest.get("campaign_plan")
        plan_path = child / str(plan_name) if isinstance(plan_name, str) else None
        plan = (
            try_load_json(plan_path)
            if plan_path is not None
            and plan_name == "challenge1_plan.json"
            and plan_path.is_file()
            else None
        )
        execution_path = child / "execution_index.json"
        execution = (
            try_load_json(execution_path) if execution_path.is_file() else None
        )
        score_name = completion.get("score_summary")
        score = (
            try_load_json(child / str(score_name))
            if isinstance(score_name, str) and score_name
            else None
        )
        valid = (
            _contract_checks_pass(
            (
                ("manifest.get('schema') == C1_RUN_SCHEMA", lambda: manifest.get('schema') == C1_RUN_SCHEMA),
                ("manifest.get('evidence_stage') == evidence_stage", lambda: manifest.get('evidence_stage') == evidence_stage),
                ("isinstance(manifest.get('run_id'), str)", lambda: isinstance(manifest.get('run_id'), str)),
                ('plan is not None', lambda: plan is not None),
                ("plan.get('schema') == C1_PLAN_SCHEMA", lambda: plan.get('schema') == C1_PLAN_SCHEMA),
                ("plan.get('run_id') == manifest.get('run_id')", lambda: plan.get('run_id') == manifest.get('run_id')),
                ("plan.get('evidence_stage') == evidence_stage", lambda: plan.get('evidence_stage') == evidence_stage),
                ("isinstance(plan.get('settings_by_set'), dict)", lambda: isinstance(plan.get('settings_by_set'), dict)),
                ("plan.get('settings_by_set') == manifest.get('settings_by_set')", lambda: plan.get('settings_by_set') == manifest.get('settings_by_set')),
                ("manifest.get('campaign_plan_schema') == C1_PLAN_SCHEMA", lambda: manifest.get('campaign_plan_schema') == C1_PLAN_SCHEMA),
                ("manifest.get('campaign_plan_sha256') == sha256_file(plan_path)", lambda: manifest.get('campaign_plan_sha256') == sha256_file(plan_path)),
                ("completion.get('campaign_plan_sha256') == manifest.get('campaign_plan_sha256')", lambda: completion.get('campaign_plan_sha256') == manifest.get('campaign_plan_sha256')),
                ('execution is not None', lambda: execution is not None),
                ("execution.get('schema') == C1_EXECUTION_INDEX_SCHEMA", lambda: execution.get('schema') == C1_EXECUTION_INDEX_SCHEMA),
                ("execution.get('run_id') == manifest.get('run_id')", lambda: execution.get('run_id') == manifest.get('run_id')),
                ("execution.get('campaign_plan') == 'challenge1_plan.json'", lambda: execution.get('campaign_plan') == 'challenge1_plan.json'),
                ("execution.get('campaign_plan_schema') == C1_PLAN_SCHEMA", lambda: execution.get('campaign_plan_schema') == C1_PLAN_SCHEMA),
                ("execution.get('campaign_plan_sha256') == manifest.get('campaign_plan_sha256')", lambda: execution.get('campaign_plan_sha256') == manifest.get('campaign_plan_sha256')),
                ('score is not None', lambda: score is not None),
                ("score.get('schema') == C1_SCORE_SCHEMA", lambda: score.get('schema') == C1_SCORE_SCHEMA),
                ("score.get('run_id') == manifest.get('run_id')", lambda: score.get('run_id') == manifest.get('run_id')),
                ("score.get('evidence_stage') == evidence_stage", lambda: score.get('evidence_stage') == evidence_stage),
                ("score.get('campaign_plan_sha256') == manifest.get('campaign_plan_sha256')", lambda: score.get('campaign_plan_sha256') == manifest.get('campaign_plan_sha256')),
                ("score.get('scoring_provenance', {}).get('campaign_plan_schema') == C1_PLAN_SCHEMA", lambda: score.get('scoring_provenance', {}).get('campaign_plan_schema') == C1_PLAN_SCHEMA),
                ("score.get('scoring_provenance', {}).get('campaign_plan_sha256') == manifest.get('campaign_plan_sha256')", lambda: score.get('scoring_provenance', {}).get('campaign_plan_sha256') == manifest.get('campaign_plan_sha256')),
                ("score.get('scoring_provenance', {}).get('source_execution_index_sha256') == sha256_file(execution_path)", lambda: score.get('scoring_provenance', {}).get('source_execution_index_sha256') == sha256_file(execution_path)),
                ("manifest.get('profile') == profile", lambda: manifest.get('profile') == profile),
                ("manifest.get('settings_preset') == preset", lambda: manifest.get('settings_preset') == preset),
                ("counts.get('selected_set_count') == selected_sets", lambda: counts.get('selected_set_count') == selected_sets),
                ("set(manifest.get('settings_by_set', {})) == set(expected_sets)", lambda: set(manifest.get('settings_by_set', {})) == set(expected_sets)),
                ("completion.get('planned_job_count') == planned_tiffs", lambda: completion.get('planned_job_count') == planned_tiffs),
                ("completion.get('planned_comparison_count') == planned_comparisons", lambda: completion.get('planned_comparison_count') == planned_comparisons),
                ("completion.get('success_job_count', 0) + completion.get('failure_job_count', 0) == planned_tiffs", lambda: completion.get('success_job_count', 0) + completion.get('failure_job_count', 0) == planned_tiffs),
                ("completion.get('success_comparison_count', 0) + completion.get('failure_comparison_count', 0) == planned_comparisons", lambda: completion.get('success_comparison_count', 0) + completion.get('failure_comparison_count', 0) == planned_comparisons),
                ("execution.get('planned_job_count') == planned_tiffs", lambda: execution.get('planned_job_count') == planned_tiffs),
                ("execution.get('success_job_count') == completion.get('success_job_count')", lambda: execution.get('success_job_count') == completion.get('success_job_count')),
                ("execution.get('failure_job_count') == completion.get('failure_job_count')", lambda: execution.get('failure_job_count') == completion.get('failure_job_count')),
                ("execution.get('planned_comparison_count') == planned_comparisons", lambda: execution.get('planned_comparison_count') == planned_comparisons),
                ("execution.get('success_comparison_count') == completion.get('success_comparison_count')", lambda: execution.get('success_comparison_count') == completion.get('success_comparison_count')),
                ("execution.get('failure_comparison_count') == completion.get('failure_comparison_count')", lambda: execution.get('failure_comparison_count') == completion.get('failure_comparison_count')),
                ("completion.get('scoring_completed') is True", lambda: completion.get('scoring_completed') is True),
                ("c1_coverage_contract_valid(completion.get('coverage'))", lambda: c1_coverage_contract_valid(completion.get('coverage'))),
                ("c1_coverage_contract_valid(completion.get('comparison_coverage'))", lambda: c1_coverage_contract_valid(completion.get('comparison_coverage'))),
                ("score.get('completion', {}).get('coverage') == completion.get('coverage')", lambda: score.get('completion', {}).get('coverage') == completion.get('coverage')),
                ("score.get('completion', {}).get('comparison_coverage') == completion.get('comparison_coverage')", lambda: score.get('completion', {}).get('comparison_coverage') == completion.get('comparison_coverage')),
                ("c1_execution_coverage_matches(execution, completion.get('coverage'))", lambda: c1_execution_coverage_matches(execution, completion.get('coverage'))),
                ("execution.get('comparison_coverage') == completion.get('comparison_coverage')", lambda: execution.get('comparison_coverage') == completion.get('comparison_coverage')),
                ("manifest.get('code_unchanged_during_run') is True", lambda: manifest.get('code_unchanged_during_run') is True),
                ("manifest.get('input_contract_unchanged_during_run') is True", lambda: manifest.get('input_contract_unchanged_during_run') is True),
                ("evidence_stage != 'publication_final' or completion.get('publication_final_integrity_valid') is True", lambda: evidence_stage != 'publication_final' or completion.get('publication_final_integrity_valid') is True),
            ), diagnostics, child,
        )
        )
        if valid:
            return child, manifest
    return None


def c2_point_support_contract_valid(
    plan: Mapping[str, Any], summary: Mapping[str, Any]
) -> bool:
    """Require nominal, product-grid, and image-edge counts to reconcile."""

    jobs = plan.get("jobs")
    accounting = summary.get("point_support_accounting")
    if not isinstance(jobs, list) or not isinstance(accounting, dict):
        return False
    nominal_total = 0
    product_total = 0
    excluded_total = 0
    expected_pairs: set[tuple[str, str]] = set()
    for job in jobs:
        if not isinstance(job, dict):
            return False
        support = job.get("evaluation_support")
        pairs = job.get("pairs")
        if not isinstance(support, dict) or not isinstance(pairs, list):
            return False
        try:
            nominal = int(job["planned_point_count_per_pair"])
            product_grid = int(job["product_grid_point_count_per_pair"])
            excluded = int(
                support[
                    "preanalysis_image_edge_excluded_point_count_per_pair"
                ]
            )
            if nominal != int(support["nominal_roi_subset_point_count_per_pair"]):
                return False
            if product_grid != int(support["product_grid_point_count_per_pair"]):
                return False
            first_x = int(support["evaluated_first_x_px"])
            last_x = int(support["evaluated_last_x_px"])
            left_excluded = int(
                support["preanalysis_left_excluded_point_count_per_pair"]
            )
            right_excluded = int(
                support["preanalysis_right_excluded_point_count_per_pair"]
            )
        except (KeyError, TypeError, ValueError):
            return False
        if nominal <= 0 or product_grid <= 0 or excluded < 0:
            return False
        if nominal != product_grid + excluded:
            return False
        if product_grid != last_x - first_x + 1:
            return False
        if excluded != left_excluded + right_excluded:
            return False
        coordinate_hash = support.get("product_grid_x_coordinate_sha256")
        if not isinstance(coordinate_hash, str) or len(coordinate_hash) != 64:
            return False
        if not support.get("support_freeze_source"):
            return False
        probe = job.get("product_support_probe")
        if not isinstance(probe, dict):
            return False
        if probe.get("measured_before_target_analysis") is not True:
            return False
        if probe.get("coordinate_source") != "opencv_backend._poi0":
            return False
        try:
            if int(probe["resolved_worker_count"]) <= 0:
                return False
        except (KeyError, TypeError, ValueError):
            return False
        job_id = job.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            return False
        for pair in pairs:
            if not isinstance(pair, str) or not pair:
                return False
            expected_pairs.add((job_id, pair))
        nominal_total += nominal * len(pairs)
        product_total += product_grid * len(pairs)
        excluded_total += excluded * len(pairs)
    try:
        observed = (
            int(accounting["nominal_roi_subset_point_count"]),
            int(accounting["product_grid_point_count"]),
            int(accounting["preanalysis_image_edge_excluded_point_count"]),
        )
    except (KeyError, TypeError, ValueError):
        return False
    pair_records = summary.get("pair_records")
    if not isinstance(pair_records, list):
        return False
    actual_pairs = {
        (str(row.get("job_id")), str(row.get("pair")))
        for row in pair_records
        if isinstance(row, dict)
    }
    return (
        len(expected_pairs) == len(pair_records)
        and actual_pairs == expected_pairs
        and observed == (nominal_total, product_total, excluded_total)
        and nominal_total == 166_020
        and nominal_total == product_total + excluded_total
        and bool(accounting.get("counting_scope"))
        and bool(accounting.get("exclusion_reason"))
    )


def c2_score_point_contract_valid(
    plan: Mapping[str, Any],
    summary: Mapping[str, Any],
    score: Mapping[str, Any],
) -> bool:
    """Require scoring to retain preanalysis exclusions in the nominal total."""

    if score.get("schema") != C2_SCORE_SCHEMA:
        return False
    if score.get("campaign_plan_sha256") != summary.get("campaign_plan_sha256"):
        return False
    accounting = summary.get("point_support_accounting")
    denominators = score.get("denominators")
    outcomes = score.get("outcomes")
    if not all(
        isinstance(item, dict)
        for item in (accounting, denominators, outcomes)
    ):
        return False
    try:
        nominal = int(accounting["nominal_roi_subset_point_count"])
        product_grid = int(accounting["product_grid_point_count"])
        preexcluded = int(
            accounting["preanalysis_image_edge_excluded_point_count"]
        )
        valid = int(outcomes["valid_point_count"])
        postinvalid = int(outcomes["postanalysis_invalid_point_count"])
        failed = int(outcomes["failed_point_count"])
        valid_jobs = int(outcomes["valid_job_metric_count"])
        failed_jobs = int(outcomes["failed_job_metric_count"])
        valid_pairs = int(outcomes["valid_pair_metric_count"])
        failed_pairs = int(outcomes["failed_pair_metric_count"])
        observed_denominators = (
            int(denominators["planned_job_count"]),
            int(denominators["planned_pair_count"]),
            int(denominators["planned_point_count"]),
            int(denominators["nominal_roi_subset_point_count"]),
            int(denominators["product_grid_point_count"]),
            int(denominators["preanalysis_image_edge_excluded_point_count"]),
        )
    except (KeyError, TypeError, ValueError):
        return False
    return bool(
        observed_denominators
        == (36, 60, nominal, nominal, product_grid, preexcluded)
        and nominal == product_grid + preexcluded
        and product_grid == valid + postinvalid
        and nominal == valid + failed
        and failed == preexcluded + postinvalid
        and valid_jobs + failed_jobs == 36
        and valid_pairs + failed_pairs == 60
    )


def find_complete_c2_child(
    run_root: Path, stage: str, *, evidence_stage: str,
    diagnostics: list[str] | None = None,
) -> tuple[Path, dict[str, Any], Path] | None:
    parent = run_root / "children" / stage
    for child in sorted(parent.glob("attempt-*"), reverse=True):
        summary_path = child / "campaign_run_summary.json"
        if not summary_path.is_file():
            if diagnostics is not None:
                diagnostics.append(f"{child.name}: run summary missing")
            continue
        summary = try_load_json(summary_path)
        if summary is None:
            if diagnostics is not None:
                diagnostics.append(f"{child.name}: run summary unreadable")
            continue
        valid_score: tuple[Path, dict[str, Any]] | None = None
        for score_path in sorted(
            child.glob("challenge2_score_attempt-*.json"), reverse=True
        ):
            candidate = try_load_json(score_path)
            if candidate is not None and candidate.get("evidence_stage") == evidence_stage:
                valid_score = (score_path, candidate)
                break
        if valid_score is None:
            if diagnostics is not None:
                diagnostics.append(f"{child.name}: no readable score with required evidence stage")
            continue
        score_path, score = valid_score
        plan_path = child / "campaign_plan.json"
        plan = try_load_json(plan_path)
        if plan is None:
            if diagnostics is not None:
                diagnostics.append(f"{child.name}: campaign plan missing or unreadable")
            continue
        pair_records = summary.get("pair_records", [])
        jobs = {row.get("job_id") for row in pair_records if row.get("job_id")}
        valid = (
            _contract_checks_pass(
            (
                ("summary.get('evidence_stage') == evidence_stage", lambda: summary.get('evidence_stage') == evidence_stage),
                ("score.get('evidence_stage') == evidence_stage", lambda: score.get('evidence_stage') == evidence_stage),
                ("plan.get('evidence_stage') == evidence_stage", lambda: plan.get('evidence_stage') == evidence_stage),
                ("plan.get('schema') == C2_PLAN_SCHEMA", lambda: plan.get('schema') == C2_PLAN_SCHEMA),
                ("plan.get('definition_schema') == C2_DEFINITION_SCHEMA", lambda: plan.get('definition_schema') == C2_DEFINITION_SCHEMA),
                ("summary.get('campaign_plan_sha256') == sha256_file(plan_path)", lambda: summary.get('campaign_plan_sha256') == sha256_file(plan_path)),
                ("set(plan.get('selected_stars', [])) == set(C2_STARS)", lambda: set(plan.get('selected_stars', [])) == set(C2_STARS)),
                ("set(plan.get('selected_subsets', [])) == set(C2_SUBSETS)", lambda: set(plan.get('selected_subsets', [])) == set(C2_SUBSETS)),
                ("plan.get('full_official_star_selection') is True", lambda: plan.get('full_official_star_selection') is True),
                ("plan.get('full_official_subset_selection') is True", lambda: plan.get('full_official_subset_selection') is True),
                ("summary.get('strain_profile') == 'grid5'", lambda: summary.get('strain_profile') == 'grid5'),
                ("summary.get('planned_job_count') == 36", lambda: summary.get('planned_job_count') == 36),
                ("summary.get('planned_pair_count') == 60", lambda: summary.get('planned_pair_count') == 60),
                ('len(pair_records) == 60', lambda: len(pair_records) == 60),
                ('len(jobs) == 36', lambda: len(jobs) == 36),
                ('c2_point_support_contract_valid(plan, summary)', lambda: c2_point_support_contract_valid(plan, summary)),
                ('c2_score_point_contract_valid(plan, summary, score)', lambda: c2_score_point_contract_valid(plan, summary, score)),
                ("summary.get('analysis_source_unchanged_during_run') is True", lambda: summary.get('analysis_source_unchanged_during_run') is True),
                ("summary.get('validation_source_unchanged_during_run') is True", lambda: summary.get('validation_source_unchanged_during_run') is True),
                ("summary.get('campaign_state_unchanged_during_run') is True", lambda: summary.get('campaign_state_unchanged_during_run') is True),
                ("summary.get('official_inputs_unchanged_during_run') is True", lambda: summary.get('official_inputs_unchanged_during_run') is True),
                ("evidence_stage != 'publication_final' or summary.get('publication_final_integrity_valid') is True", lambda: evidence_stage != 'publication_final' or summary.get('publication_final_integrity_valid') is True),
            ), diagnostics, child,
        )
        )
        if valid:
            return child, summary, score_path
    return None


def find_complete_c2_raw_child(
    run_root: Path, stage: str, *, evidence_stage: str
) -> tuple[Path, dict[str, Any]] | None:
    """Find fully accounted raw output even when scoring was interrupted."""

    parent = run_root / "children" / stage
    for child in sorted(parent.glob("attempt-*"), reverse=True):
        summary_path = child / "campaign_run_summary.json"
        if not summary_path.is_file():
            continue
        summary = try_load_json(summary_path)
        if summary is None:
            continue
        plan_path = child / "campaign_plan.json"
        plan = try_load_json(plan_path)
        if plan is None:
            continue
        pair_records = summary.get("pair_records", [])
        jobs = {row.get("job_id") for row in pair_records if row.get("job_id")}
        valid = (
            summary.get("evidence_stage") == evidence_stage
            and plan.get("evidence_stage") == evidence_stage
            and plan.get("schema") == C2_PLAN_SCHEMA
            and plan.get("definition_schema") == C2_DEFINITION_SCHEMA
            and summary.get("campaign_plan_sha256") == sha256_file(plan_path)
            and set(plan.get("selected_stars", [])) == set(C2_STARS)
            and set(plan.get("selected_subsets", [])) == set(C2_SUBSETS)
            and summary.get("strain_profile") == "grid5"
            and summary.get("planned_job_count") == 36
            and summary.get("planned_pair_count") == 60
            and len(pair_records) == 60
            and len(jobs) == 36
            and c2_point_support_contract_valid(plan, summary)
            and summary.get("analysis_source_unchanged_during_run") is True
            and summary.get("validation_source_unchanged_during_run") is True
            and summary.get("campaign_state_unchanged_during_run") is True
            and summary.get("official_inputs_unchanged_during_run") is True
            and (
                evidence_stage != "publication_final"
                or summary.get("publication_final_integrity_valid") is True
            )
        )
        if valid:
            return child, summary
    return None


def complete_stage(
    run_root: Path,
    stage: str,
    *,
    attempt: int,
    command_attempts: Sequence[int] | None = None,
    command_attempt_roles: Mapping[int, str] | None = None,
    evidence_stage: str,
    child: Path | None,
    details: Mapping[str, Any],
) -> None:
    normalized_attempts = normalize_command_attempt_numbers(
        [attempt] if command_attempts is None else command_attempts,
        completion_attempt=attempt,
        stage=stage,
    )
    if command_attempt_roles is None:
        roles = {number: "stage_command" for number in normalized_attempts}
    else:
        try:
            roles = {
                int(number): str(role)
                for number, role in command_attempt_roles.items()
            }
        except (TypeError, ValueError) as exc:
            raise CampaignError(f"{stage} command attempt roles are invalid") from exc
        if set(roles) != set(normalized_attempts) or any(
            not role for role in roles.values()
        ):
            raise CampaignError(f"{stage} command attempt roles differ")
    # Validate before writing the immutable stage_complete.json.  An adopted
    # child without its real command evidence remains resumable instead of
    # leaving an unsealable completion marker.
    require_adopted_attempt_child_alignment(
        run_root,
        stage,
        normalized_attempts,
        roles,
        child,
    )
    _, attempt_evidence = require_stage_attempt_evidence(
        run_root,
        stage,
        normalized_attempts,
        roles,
    )
    payload = {
        "schema": SCHEMA,
        "stage": stage,
        "status": "pipeline_complete",
        "completed_utc": utc_now(),
        "attempt": attempt,
        "command_attempts": normalized_attempts,
        "command_attempt_evidence": attempt_evidence,
        "evidence_stage": evidence_stage,
        "child": relative_to_run(child, run_root) if child else None,
        "details": dict(details),
    }
    _write_stage_artifact_seal(run_root, stage, completion_payload=payload)
    _publish_sealed_stage_completion(run_root, stage, evidence_stage=evidence_stage)


def _c1_stage_contract(stage: str) -> dict[str, Any]:
    if stage == STAGE_C1_COMMON:
        return {
            "planned_tiffs": 251,
            "planned_comparisons": 232,
            "selected_sets": 19,
            "profile": "pilot",
            "preset": "common",
            "expected_sets": C1_ALL_SETS,
        }
    if stage == STAGE_C1_CONDITION:
        return {
            "planned_tiffs": 125,
            "planned_comparisons": 116,
            "selected_sets": 9,
            "profile": "full",
            "preset": "official_condition_fit_v1",
            "expected_sets": CONDITION_FIT_SETS,
        }
    if stage == STAGE_C1_DENSITY:
        return {
            "planned_tiffs": 24,
            "planned_comparisons": 21,
            "selected_sets": 3,
            "profile": "full",
            "preset": "common",
            "expected_sets": OFFICIAL_DENSITY_SETS,
        }
    raise CampaignError(f"unknown Challenge 1 stage: {stage}")


def verify_completed_stage_contract(
    run_root: Path,
    stage: str,
    *,
    evidence_stage: str,
    start_manifest: Mapping[str, Any] | None = None,
    pending_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Revalidate a sealed completed stage before trusting or skipping it."""

    if pending_record is None:
        if not is_stage_complete(run_root, stage):
            raise CampaignError(f"{stage} is not complete")
        record = load_json(stage_complete_path(run_root, stage))
    else:
        record = dict(pending_record)
        if record.get("status") != "pipeline_complete":
            raise CampaignError(f"{stage} pending completion status differs")
    if record.get("schema") != SCHEMA or record.get("stage") != stage:
        raise CampaignError(f"{stage} completion contract differs")
    if record.get("evidence_stage") != evidence_stage:
        raise CampaignError(f"{stage} evidence label differs from the campaign")
    details = record.get("details")
    if not isinstance(details, dict):
        raise CampaignError(f"{stage} completion details are missing")

    if stage == STAGE_PREFLIGHT:
        report_path = resolve_run_artifact(
            run_root, str(details.get("asset_report") or ""), "preflight report"
        )
        report = load_json(report_path)
        if not (
            report.get("complete") is True
            and int(report.get("planned_sets", -1)) == 25
            and int(report.get("valid_sets", -1)) == 25
            and isinstance(report.get("truth_assets"), dict)
            and report["truth_assets"].get("complete") is True
            and int(report["truth_assets"].get("planned_truth_assets", -1)) == 4
            and int(report["truth_assets"].get("valid_truth_assets", -1)) == 4
            and int(details.get("official_sets_planned", -1)) == 25
            and int(details.get("official_sets_valid", -1)) == 25
            and int(details.get("truth_assets_planned", -1)) == 4
            and int(details.get("truth_assets_valid", -1)) == 4
            and int(details.get("test_command_failures", -1)) == 0
        ):
            raise CampaignError("preflight semantic contract is no longer valid")
        if evidence_stage == "publication_final":
            manifest = (
                start_manifest
                if start_manifest is not None
                else load_json(run_root / "run_manifest_start.json")
            )
            require_product_full_suite_evidence(
                run_root, manifest, pending_preflight_record=record if pending_record is not None else None
            )
        return record

    if stage in {STAGE_C1_COMMON, STAGE_C1_CONDITION, STAGE_C1_DENSITY}:
        contract = _c1_stage_contract(stage)
        rejections: list[str] = []
        existing = find_complete_c1_child(
            run_root,
            stage,
            evidence_stage=evidence_stage,
            diagnostics=rejections,
            **contract,
        )
        if existing is None:
            raise CampaignError(f"{stage} sealed child no longer passes its semantic contract; failed checks: "
                                + "; ".join(rejections[-4:] or ["no candidate child"]))
        child, manifest = existing
        if relative_to_run(child, run_root) != record.get("child"):
            raise CampaignError(f"{stage} sealed child differs from the completed child")
        completion = manifest["completion"]
        expected_details = {
            "planned_tiffs": completion["planned_job_count"],
            "successful_tiffs": completion["success_job_count"],
            "failed_tiffs": completion["failure_job_count"],
            "planned_comparisons": completion["planned_comparison_count"],
            "successful_comparisons": completion["success_comparison_count"],
            "failed_comparisons": completion["failure_comparison_count"],
        }
        if any(details.get(key) != value for key, value in expected_details.items()):
            raise CampaignError(f"{stage} completion counts differ from its child run")
        return record

    if stage == STAGE_C2_GRID5:
        rejections = []
        existing = find_complete_c2_child(
            run_root, stage, evidence_stage=evidence_stage, diagnostics=rejections
        )
        if existing is None:
            raise CampaignError("Challenge 2 sealed child no longer passes its contract; failed checks: "
                                + "; ".join(rejections[-4:] or ["no candidate child"]))
        child, summary, score_path = existing
        if relative_to_run(child, run_root) != record.get("child"):
            raise CampaignError("Challenge 2 sealed child differs")
        if relative_to_run(score_path, run_root) != details.get("score"):
            raise CampaignError("Challenge 2 sealed score reference differs")
        score = load_json(score_path)
        expected_details = {
            "planned_conditions": summary["planned_job_count"],
            "planned_pairs": summary["planned_pair_count"],
            "successful_pairs": summary["completed_pair_count"],
            "failed_pairs": summary["failed_pair_count"],
            "valid_condition_metrics": score["outcomes"]["valid_job_metric_count"],
            "failed_condition_metrics": score["outcomes"]["failed_job_metric_count"],
            "valid_pair_metrics": score["outcomes"]["valid_pair_metric_count"],
            "failed_pair_metrics": score["outcomes"]["failed_pair_metric_count"],
        }
        expected_details["accounted_conditions"] = len(
            {row["job_id"] for row in summary.get("pair_records", [])}
        )
        if any(details.get(key) != value for key, value in expected_details.items()):
            raise CampaignError("Challenge 2 completion counts differ from its child")
        return record

    if stage == STAGE_PARTICIPANT:
        report_path = resolve_run_artifact(
            run_root, str(details.get("report") or ""), "participant report"
        )
        report = load_json(report_path)
        child = _stage_child_path(run_root, record)
        if child is None or report_path.parent != child:
            raise CampaignError("participant report differs from the completed child")
        coverage = report.get("coverage")
        if not isinstance(coverage, dict):
            raise CampaignError("participant report coverage is missing")
        expected_details = {
            "expected_source_files": coverage.get("expected_source_files"),
            "present_nonempty_source_files": coverage.get(
                "present_nonempty_source_files"
            ),
            "present_empty_source_files": coverage.get("present_empty_source_files"),
            "missing_source_files": coverage.get("missing_source_files"),
            "parser_failure_count": coverage.get("parser_failure_count"),
        }
        if not (
            coverage.get("input_contract_complete") is True
            and coverage.get("parser_complete") is True
            and all(details.get(key) == value for key, value in expected_details.items())
        ):
            raise CampaignError("participant report semantic contract is no longer valid")
        return record

    raise CampaignError(f"unknown completed stage: {stage}")


def _publish_sealed_stage_completion(
    run_root: Path, stage: str, *, evidence_stage: str,
    start_manifest: Mapping[str, Any] | None = None,
) -> None:
    """Write the missing completion record from the copy stored in the stage's artifact seal.

    The stage is verified against that record first.
    """
    seal = load_json(stage_artifact_seal_path(run_root, stage))
    if seal.get("schema") != STAGE_ARTIFACT_SEAL_SCHEMA or not isinstance(seal.get("commit_record"), dict):
        raise CampaignError(f"{stage} seal cannot recover a missing completion record")
    record = seal["commit_record"]
    verify_completed_stage_contract(run_root, stage, evidence_stage=evidence_stage,
                                    start_manifest=start_manifest, pending_record=record)
    # Recheck every artifact after semantic checks; no new seal is synthesized.
    verified = verify_stage_artifact_seal(run_root, stage)
    if verified != seal:
        raise CampaignError(f"{stage} seal changed while verifying pending completion")
    write_json_new(stage_complete_path(run_root, stage), record)


def verify_declared_completed_stages(
    run_root: Path,
    mode: str,
    start_manifest: Mapping[str, Any],
) -> list[str]:
    """Verify every completion marker and reject stages outside the campaign."""

    allowed = set(stage_order_for_mode(mode))
    verified: list[str] = []
    for stage in FULL_STAGE_ORDER:
        completion_exists = stage_complete_path(run_root, stage).exists()
        seal_exists = stage_artifact_seal_path(run_root, stage).exists()
        if stage not in allowed and (completion_exists or seal_exists):
            raise CampaignError(f"completed stage {stage} is outside campaign mode {mode}")
        if seal_exists and not completion_exists:
            _publish_sealed_stage_completion(
                run_root, stage, evidence_stage=evidence_stage_for_mode(mode),
                start_manifest=start_manifest,
            )
            completion_exists = True
        if not completion_exists:
            continue
        verify_completed_stage_contract(
            run_root,
            stage,
            evidence_stage=evidence_stage_for_mode(mode),
            start_manifest=start_manifest,
        )
        verified.append(stage)
    return verified


def execute_preflight(
    run_root: Path, asset_root: Path, evidence_stage: str, n_workers: int
) -> None:
    if stage_complete_path(run_root, STAGE_PREFLIGHT).exists():
        verify_completed_stage_contract(
            run_root,
            STAGE_PREFLIGHT,
            evidence_stage=evidence_stage,
            start_manifest=load_json(run_root / "run_manifest_start.json"),
        )
        print("SKIP preflight: already complete", flush=True)
        return
    attempt = next_attempt(run_root, STAGE_PREFLIGHT)
    attempt_dir = run_root / "stages" / STAGE_PREFLIGHT / f"attempt-{attempt:03d}"
    commands = command_plan(
        STAGE_PREFLIGHT,
        evidence_stage=evidence_stage,
        asset_root=asset_root,
        participant_root=DEFAULT_PARTICIPANT_ROOT,
        run_root=run_root,
        attempt=attempt,
        n_workers=n_workers,
    )
    write_json_new(
        attempt_dir / "start.json",
        {"started_utc": utc_now(), "commands": commands},
    )
    results: list[dict[str, Any]] = []
    asset_report: dict[str, Any] | None = None
    start_manifest = load_json(run_root / "run_manifest_start.json")
    product_evidence_path: Path | None = None
    product_evidence: dict[str, Any] | None = None
    pytest_passed = 0
    pytest_skipped = 0
    for index, command in enumerate(commands):
        log_path = attempt_dir / f"command-{index + 1:02d}.log"
        result = run_logged(
            command,
            log_path,
            echo=index != 0,
        )
        results.append({key: value for key, value in result.items() if key != "stdout"})
        if index == 0 and result["return_code"] == 0:
            try:
                asset_report = json.loads(result["stdout"])
            except json.JSONDecodeError as exc:
                raise CampaignError("asset verifier did not return valid JSON") from exc
            write_json_new(attempt_dir / "asset_report.json", asset_report)
            print(
                "official archive inputs: "
                f"valid {asset_report.get('valid_sets')}/"
                f"{asset_report.get('planned_sets')}",
                flush=True,
            )
            truth_report = asset_report.get("truth_assets", {})
            print(
                "official Challenge 1 truth inputs: "
                f"valid {truth_report.get('valid_truth_assets')}/"
                f"{truth_report.get('planned_truth_assets')}",
                flush=True,
            )
        elif is_product_full_suite_command(command):
            product_evidence = build_product_full_suite_evidence(
                run_root=run_root,
                command=command,
                result=result,
                log_path=log_path,
                start_manifest=start_manifest,
            )
            product_evidence_path = attempt_dir / "product_full_suite_evidence.json"
            write_json_new(product_evidence_path, product_evidence)
        elif "pytest" in command:
            passed_matches = re.findall(r"(\d+) passed", result["stdout"])
            skipped_matches = re.findall(r"(\d+) skipped", result["stdout"])
            pytest_passed += sum(int(value) for value in passed_matches[-1:])
            pytest_skipped += sum(int(value) for value in skipped_matches[-1:])
        product_gate_failed = bool(
            is_product_full_suite_command(command)
            and (
                product_evidence is None
                or product_evidence.get("publication_final_gate_satisfied") is not True
            )
        )
        if result["return_code"] != 0 or product_gate_failed:
            write_json_new(
                attempt_dir / "completion.json",
                {"completed_utc": utc_now(), "status": "failed", "commands": results},
            )
            if result["return_code"] == 0 and product_evidence_path is not None:
                raise CampaignError(
                    "product full-suite gate not satisfied although the command exited 0: "
                    f"{command}; see {product_evidence_path} (a clean commit, unchanged "
                    "sources and HEAD, and no failed tests are required)"
                )
            raise CampaignError(
                f"preflight command failed (exit {result['return_code']}): {command}; "
                f"see {log_path} for missing or mismatched inputs and diagnostics"
            )
    if asset_report is None or asset_report.get("complete") is not True:
        raise CampaignError("not all 25 official archives passed preflight")
    truth_report = asset_report.get("truth_assets")
    if not isinstance(truth_report, dict) or not (
        truth_report.get("complete") is True
        and truth_report.get("planned_truth_assets") == 4
        and truth_report.get("valid_truth_assets") == 4
    ):
        raise CampaignError("not all four official Challenge 1 truth inputs passed preflight")
    write_json_new(
        attempt_dir / "completion.json",
        {"completed_utc": utc_now(), "status": "passed", "commands": results},
    )
    complete_stage(
        run_root,
        STAGE_PREFLIGHT,
        attempt=attempt,
        evidence_stage=evidence_stage,
        child=None,
        details={
            "asset_report": relative_to_run(attempt_dir / "asset_report.json", run_root),
            "official_sets_valid": asset_report.get("valid_sets"),
            "official_sets_planned": asset_report.get("planned_sets"),
            "truth_assets_valid": truth_report.get("valid_truth_assets"),
            "truth_assets_planned": truth_report.get("planned_truth_assets"),
            "test_file_count": sum("pytest" in command for command in commands),
            "pytest_passed": pytest_passed,
            "pytest_skipped": pytest_skipped,
            "test_command_failures": 0,
            "product_full_suite_required": evidence_stage == "publication_final",
            "product_full_suite_evidence": (
                relative_to_run(product_evidence_path, run_root)
                if product_evidence_path is not None
                else None
            ),
        },
    )


def execute_c1_stage(
    run_root: Path,
    stage: str,
    *,
    evidence_stage: str,
    asset_root: Path,
    participant_root: Path,
    n_workers: int,
    planned_tiffs: int,
    planned_comparisons: int,
    selected_sets: int,
    profile: str,
    preset: str,
    expected_sets: Sequence[str],
) -> None:
    if stage_complete_path(run_root, stage).exists():
        verify_completed_stage_contract(
            run_root,
            stage,
            evidence_stage=evidence_stage,
            start_manifest=load_json(run_root / "run_manifest_start.json"),
        )
        print(f"SKIP {stage}: already complete", flush=True)
        return
    existing = find_complete_c1_child(
        run_root,
        stage,
        evidence_stage=evidence_stage,
        planned_tiffs=planned_tiffs,
        planned_comparisons=planned_comparisons,
        selected_sets=selected_sets,
        profile=profile,
        preset=preset,
        expected_sets=expected_sets,
    )
    launched_attempt: int | None = None
    if existing is None:
        launched_attempt = next_attempt(run_root, stage)
        attempt = launched_attempt
        attempt_dir = run_root / "stages" / stage / f"attempt-{attempt:03d}"
        commands = command_plan(
            stage,
            evidence_stage=evidence_stage,
            asset_root=asset_root,
            participant_root=participant_root,
            run_root=run_root,
            attempt=attempt,
            n_workers=n_workers,
        )
        write_json_new(
            attempt_dir / "start.json",
            {"started_utc": utc_now(), "commands": commands},
        )
        result = run_logged(commands[0], attempt_dir / "command-01.log")
        write_json_new(
            attempt_dir / "completion.json",
            {
                "completed_utc": utc_now(),
                "status": "passed" if result["return_code"] == 0 else "failed",
                "command": {key: value for key, value in result.items() if key != "stdout"},
            },
        )
        if result["return_code"] != 0:
            raise CampaignError(f"{stage} child runner failed")
        existing = find_complete_c1_child(
            run_root,
            stage,
            evidence_stage=evidence_stage,
            planned_tiffs=planned_tiffs,
            planned_comparisons=planned_comparisons,
            selected_sets=selected_sets,
            profile=profile,
            preset=preset,
            expected_sets=expected_sets,
        )
    if existing is None:
        raise CampaignError(f"{stage} did not produce a contract-complete child run")
    child, manifest = existing
    child_attempt = c1_child_attempt_number(run_root, stage, child)
    if launched_attempt is not None and child_attempt != launched_attempt:
        raise CampaignError(f"{stage} runner produced a child under a different attempt")
    completion = manifest["completion"]
    complete_stage(
        run_root,
        stage,
        attempt=child_attempt,
        command_attempts=[child_attempt],
        command_attempt_roles={child_attempt: "challenge1_child_generation"},
        evidence_stage=evidence_stage,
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


def execute_c2_stage(
    run_root: Path,
    *,
    evidence_stage: str,
    asset_root: Path,
    participant_root: Path,
    n_workers: int,
) -> None:
    stage = STAGE_C2_GRID5
    if stage_complete_path(run_root, stage).exists():
        verify_completed_stage_contract(
            run_root,
            stage,
            evidence_stage=evidence_stage,
            start_manifest=load_json(run_root / "run_manifest_start.json"),
        )
        print(f"SKIP {stage}: already complete", flush=True)
        return
    existing = find_complete_c2_child(run_root, stage, evidence_stage=evidence_stage)
    launched_attempt: int | None = None
    if existing is None:
        launched_attempt = next_attempt(run_root, stage)
        attempt = launched_attempt
        attempt_dir = run_root / "stages" / stage / f"attempt-{attempt:03d}"
        raw_existing = find_complete_c2_raw_child(
            run_root, stage, evidence_stage=evidence_stage
        )
        if raw_existing is None:
            commands = command_plan(
                stage,
                evidence_stage=evidence_stage,
                asset_root=asset_root,
                participant_root=participant_root,
                run_root=run_root,
                attempt=attempt,
                n_workers=n_workers,
            )
        else:
            # Raw DIC is the expensive part.  If interruption occurred after
            # all 60 pairs, resume only the deterministic scorer and retain
            # the original raw child directory.
            raw_child, _ = raw_existing
            score_output = raw_child / f"challenge2_score_attempt-{attempt:03d}.json"
            commands = [
                [
                    str(Path(sys.executable).resolve()),
                    "-B",
                    str(HERE / "score_challenge2.py"),
                    str(raw_child),
                    "--output",
                    str(score_output),
                ]
            ]
        write_json_new(
            attempt_dir / "start.json",
            {"started_utc": utc_now(), "commands": commands},
        )
        results: list[dict[str, Any]] = []
        for index, command in enumerate(commands):
            result = run_logged(command, attempt_dir / f"command-{index + 1:02d}.log")
            results.append({key: value for key, value in result.items() if key != "stdout"})
            if result["return_code"] != 0:
                write_json_new(
                    attempt_dir / "completion.json",
                    {"completed_utc": utc_now(), "status": "failed", "commands": results},
                )
                raise CampaignError(f"{stage} command failed")
        write_json_new(
            attempt_dir / "completion.json",
            {"completed_utc": utc_now(), "status": "passed", "commands": results},
        )
        existing = find_complete_c2_child(run_root, stage, evidence_stage=evidence_stage)
    if existing is None:
        raise CampaignError("Challenge 2 did not produce 36 accounted conditions and 60 pairs")
    child, summary, score_path = existing
    command_attempts = c2_contributing_attempt_numbers(
        run_root,
        stage,
        child,
        score_path,
    )
    if launched_attempt is not None and launched_attempt not in command_attempts:
        raise CampaignError(
            "Challenge 2 resumed command is not represented by the adopted child"
        )
    score = load_json(score_path)
    if len(command_attempts) == 1:
        command_attempt_roles = {
            command_attempts[0]: "challenge2_raw_generation_and_scoring"
        }
    else:
        command_attempt_roles = {
            command_attempts[0]: "challenge2_raw_child_generation",
            command_attempts[-1]: "challenge2_resumed_scoring",
        }
    complete_stage(
        run_root,
        stage,
        attempt=command_attempts[-1],
        command_attempts=command_attempts,
        command_attempt_roles=command_attempt_roles,
        evidence_stage=evidence_stage,
        child=child,
        details={
            "planned_conditions": summary["planned_job_count"],
            "accounted_conditions": len(
                {row["job_id"] for row in summary.get("pair_records", [])}
            ),
            "planned_pairs": summary["planned_pair_count"],
            "successful_pairs": summary["completed_pair_count"],
            "failed_pairs": summary["failed_pair_count"],
            "valid_condition_metrics": score["outcomes"]["valid_job_metric_count"],
            "failed_condition_metrics": score["outcomes"]["failed_job_metric_count"],
            "valid_pair_metrics": score["outcomes"]["valid_pair_metric_count"],
            "failed_pair_metrics": score["outcomes"]["failed_pair_metric_count"],
            "score": relative_to_run(score_path, run_root),
        },
    )


def execute_participant_stage(
    run_root: Path,
    *,
    evidence_stage: str,
    asset_root: Path,
    participant_root: Path,
    n_workers: int,
) -> None:
    stage = STAGE_PARTICIPANT
    if stage_complete_path(run_root, stage).exists():
        verify_completed_stage_contract(
            run_root,
            stage,
            evidence_stage=evidence_stage,
            start_manifest=load_json(run_root / "run_manifest_start.json"),
        )
        print(f"SKIP {stage}: already complete", flush=True)
        return
    attempt = next_attempt(run_root, stage)
    attempt_dir = run_root / "stages" / stage / f"attempt-{attempt:03d}"
    commands = command_plan(
        stage,
        evidence_stage=evidence_stage,
        asset_root=asset_root,
        participant_root=participant_root,
        run_root=run_root,
        attempt=attempt,
        n_workers=n_workers,
    )
    output = run_root / "children" / stage / f"attempt-{attempt:03d}" / "participant_mei_summary.json"
    output.parent.mkdir(parents=True, exist_ok=False)
    write_json_new(attempt_dir / "start.json", {"started_utc": utc_now(), "commands": commands})
    result = run_logged(commands[0], attempt_dir / "command-01.log")
    write_json_new(
        attempt_dir / "completion.json",
        {
            "completed_utc": utc_now(),
            "status": "passed" if result["return_code"] == 0 else "failed",
            "command": {key: value for key, value in result.items() if key != "stdout"},
        },
    )
    if result["return_code"] != 0 or not output.is_file():
        raise CampaignError("official participant reference rescoring failed")
    payload = load_json(output)
    coverage = payload.get("coverage", {})
    if not coverage.get("input_contract_complete") or not coverage.get("parser_complete"):
        raise CampaignError("participant inputs or parser coverage are incomplete")
    complete_stage(
        run_root,
        stage,
        attempt=attempt,
        evidence_stage=evidence_stage,
        child=output.parent,
        details={
            "report": relative_to_run(output, run_root),
            "expected_source_files": coverage.get("expected_source_files"),
            "present_nonempty_source_files": coverage.get("present_nonempty_source_files"),
            "present_empty_source_files": coverage.get("present_empty_source_files"),
            "missing_source_files": coverage.get("missing_source_files"),
            "parser_failure_count": coverage.get("parser_failure_count"),
        },
    )


def asset_report_from_preflight(
    run_root: Path, *, verify_seal: bool = True
) -> dict[str, Any] | None:
    path = stage_complete_path(run_root, STAGE_PREFLIGHT)
    if not path.is_file():
        return None
    if verify_seal:
        is_stage_complete(run_root, STAGE_PREFLIGHT)
    stage = load_json(path)
    report_rel = stage.get("details", {}).get("asset_report")
    if not report_rel:
        return None
    report_path = run_root / str(report_rel)
    return load_json(report_path) if report_path.is_file() else None


def c1_denominator_summary(
    run_root: Path, stage: str, *, verify_seal: bool = True
) -> dict[str, Any]:
    if not stage_complete_path(run_root, stage).is_file():
        return {}
    if verify_seal:
        is_stage_complete(run_root, stage)
    stage_record = load_json(stage_complete_path(run_root, stage))
    child = run_root / str(stage_record["child"])
    manifest = load_json(child / "run_manifest.json")
    completion = manifest["completion"]
    planned = int(completion["planned_job_count"])
    success = int(completion["success_job_count"])
    failure = int(completion["failure_job_count"])
    planned_comparison = int(completion["planned_comparison_count"])
    success_comparison = int(completion["success_comparison_count"])
    failure_comparison = int(completion["failure_comparison_count"])
    coverage = completion.get("coverage")
    comparison_coverage = completion.get("comparison_coverage")
    if not c1_coverage_contract_valid(coverage):
        raise CampaignError(f"{stage} all-frame point coverage is invalid")
    if not c1_coverage_contract_valid(comparison_coverage):
        raise CampaignError(f"{stage} comparison point coverage is invalid")
    return {
        "planned_tiffs": planned,
        "successful_tiffs": success,
        "failed_tiffs": failure,
        "unexecuted_tiffs": max(0, planned - success - failure),
        "planned_comparisons": planned_comparison,
        "successful_comparisons": success_comparison,
        "failed_comparisons": failure_comparison,
        "unexecuted_comparisons": max(
            0, planned_comparison - success_comparison - failure_comparison
        ),
        "selected_groups": manifest.get("counts", {}).get("selected_set_count"),
        "evidence_stage": manifest.get("evidence_stage"),
        "all_tiff_point_coverage": coverage,
        "comparison_point_coverage": comparison_coverage,
    }


def c2_denominator_summary(
    run_root: Path, *, verify_seal: bool = True
) -> dict[str, Any]:
    if not stage_complete_path(run_root, STAGE_C2_GRID5).is_file():
        return {}
    if verify_seal:
        is_stage_complete(run_root, STAGE_C2_GRID5)
    stage_record = load_json(stage_complete_path(run_root, STAGE_C2_GRID5))
    child = run_root / str(stage_record["child"])
    summary = load_json(child / "campaign_run_summary.json")
    plan = load_json(child / "campaign_plan.json")
    score_reference = stage_record.get("details", {}).get("score")
    score_path = (
        run_root / str(score_reference)
        if isinstance(score_reference, str) and score_reference
        else None
    )
    if score_path is None or not score_path.is_file():
        candidates = sorted(
            child.glob("challenge2_score_attempt-*.json"), reverse=True
        )
        score_path = candidates[0] if candidates else None
    score = load_json(score_path) if score_path is not None else {}
    if not c2_point_support_contract_valid(plan, summary):
        raise CampaignError("Challenge 2 raw point-support accounting is invalid")
    if not c2_score_point_contract_valid(plan, summary, score):
        raise CampaignError("Challenge 2 score point accounting is invalid")
    pair_records = summary.get("pair_records", [])
    jobs = {str(row.get("job_id")) for row in pair_records if row.get("job_id")}
    failed_jobs = {
        str(row.get("job_id"))
        for row in pair_records
        if row.get("job_id") and row.get("status") != "completed"
    }
    planned_jobs = int(summary.get("planned_job_count", 0))
    planned_pairs = int(summary.get("planned_pair_count", 0))
    successful_pairs = int(summary.get("completed_pair_count", 0))
    failed_pairs = int(summary.get("failed_pair_count", 0))
    return {
        "planned_conditions": planned_jobs,
        "accounted_conditions": len(jobs),
        "conditions_with_at_least_one_failed_pair": len(failed_jobs),
        "unexecuted_conditions": max(0, planned_jobs - len(jobs)),
        "planned_pairs": planned_pairs,
        "successful_pairs": successful_pairs,
        "failed_pairs": failed_pairs,
        "unexecuted_pairs": max(0, planned_pairs - successful_pairs - failed_pairs),
        "selected_groups": 6 if len(jobs) == 36 else None,
        "evidence_stage": summary.get("evidence_stage"),
        "point_support_accounting": summary.get("point_support_accounting"),
        "score_point_outcomes": {
            "valid_point_count": score["outcomes"]["valid_point_count"],
            "postanalysis_invalid_point_count": score["outcomes"][
                "postanalysis_invalid_point_count"
            ],
            "failed_point_count": score["outcomes"]["failed_point_count"],
            "identity": (
                "failed = preanalysis_image_edge_excluded + postanalysis_invalid"
            ),
        },
        "score_metric_outcomes": {
            "valid_condition_metric_count": score["outcomes"][
                "valid_job_metric_count"
            ],
            "failed_condition_metric_count": score["outcomes"][
                "failed_job_metric_count"
            ],
            "valid_pair_metric_count": score["outcomes"][
                "valid_pair_metric_count"
            ],
            "failed_pair_metric_count": score["outcomes"][
                "failed_pair_metric_count"
            ],
            "interpretation": (
                "metric failures are scientific outcomes retained in the 36-condition "
                "and 60-pair denominators, not scorer process failures"
            ),
        },
    }


def participant_denominator_summary(
    run_root: Path, *, verify_seal: bool = True
) -> dict[str, Any]:
    if not stage_complete_path(run_root, STAGE_PARTICIPANT).is_file():
        return {}
    if verify_seal:
        is_stage_complete(run_root, STAGE_PARTICIPANT)
    stage_record = load_json(stage_complete_path(run_root, STAGE_PARTICIPANT))
    details = stage_record.get("details", {})
    expected = int(details.get("expected_source_files") or 0)
    nonempty = int(details.get("present_nonempty_source_files") or 0)
    empty = int(details.get("present_empty_source_files") or 0)
    missing = int(details.get("missing_source_files") or 0)
    parser_failures = int(details.get("parser_failure_count") or 0)
    return {
        "expected_source_files": expected,
        "present_nonempty_source_files": nonempty,
        "present_empty_source_files": empty,
        "missing_source_files": missing,
        "parser_failure_count": parser_failures,
        "unaccounted_source_files": max(0, expected - nonempty - empty - missing),
        "input_and_parser_contract_complete": bool(
            expected == 54
            and nonempty == 52
            and empty == 2
            and missing == 0
            and parser_failures == 0
        ),
        "report": details.get("report"),
    }


def _current_stage_seal_records(run_root: Path, mode: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for stage in stage_order_for_mode(mode):
        if not stage_complete_path(run_root, stage).exists():
            continue
        seal_path = stage_artifact_seal_path(run_root, stage)
        record = artifact_record(seal_path, run_root)
        records.append({"stage": stage, **record})
    return records


def _write_final_summary_seal(
    run_root: Path,
    mode: str,
    start_manifest: Mapping[str, Any],
    *, summary_payload: Mapping[str, Any] | None = None,
) -> Path:
    summary_path = final_summary_path(run_root)
    summary = dict(summary_payload) if summary_payload is not None else load_json(summary_path)
    summary_record = (_json_artifact_record(summary_path, summary, run_root)
                      if summary_payload is not None else artifact_record(summary_path, run_root))
    _, start_manifest_record = authenticated_start_manifest(
        run_root,
        supplied_manifest=start_manifest,
    )
    stage_records = _current_stage_seal_records(run_root, mode)
    sealed_records = {
        "start_manifest": start_manifest_record,
        "summary": summary_record,
        "stage_seals": stage_records,
    }
    payload = {
        "schema": FINAL_SUMMARY_SEAL_SCHEMA,
        "commit_record": summary,
        "mode": mode,
        "evidence_stage": evidence_stage_for_mode(mode),
        "created_utc": utc_now(),
        "start_manifest": start_manifest_record,
        "summary": summary_record,
        "stage_seals": stage_records,
        "sealed_records_sha256": canonical_json_sha256(sealed_records),
        "verification_rule": (
            "load and authenticate the on-disk campaign start manifest, verify every "
            "completed-stage seal and semantic contract, then require the start "
            "manifest, final summary, and stage-seal files to match these size and "
            "SHA-256 records"
        ),
    }
    path = final_summary_seal_path(run_root)
    write_json_new(path, payload)
    authenticated_start_manifest(
        run_root,
        supplied_manifest=start_manifest,
        sealed_record=start_manifest_record,
    )
    return path


def verify_final_summary(
    run_root: Path,
    start_manifest: Mapping[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Verify the final summary, its sibling seal, and every sealed stage."""

    summary_path = final_summary_path(run_root)
    seal_path = final_summary_seal_path(run_root)
    if not seal_path.is_file():
        raise CampaignError("final summary or its sibling seal is missing")
    seal = load_json(seal_path)
    if seal.get("schema") not in {FINAL_SUMMARY_SEAL_SCHEMA, LEGACY_FINAL_SUMMARY_SEAL_SCHEMA}:
        raise CampaignError("final summary seal schema differs")
    if seal.get("mode") != mode or seal.get("evidence_stage") != evidence_stage_for_mode(mode):
        raise CampaignError("final summary seal campaign label differs")
    sealed_start_manifest = seal.get("start_manifest")
    if not isinstance(sealed_start_manifest, dict):
        raise CampaignError("final summary seal lacks the campaign start manifest")
    on_disk_start_manifest, current_start_manifest = authenticated_start_manifest(
        run_root,
        supplied_manifest=start_manifest,
        sealed_record=sealed_start_manifest,
    )
    if on_disk_start_manifest.get("mode") != mode:
        raise CampaignError("campaign start manifest mode differs from final summary")
    verify_declared_completed_stages(run_root, mode, on_disk_start_manifest)
    pending = not summary_path.is_file()
    if pending:
        if seal.get("schema") != FINAL_SUMMARY_SEAL_SCHEMA or not isinstance(seal.get("commit_record"), dict):
            raise CampaignError("final summary or its sibling seal is missing")
        summary = seal["commit_record"]
    else:
        summary = load_json(summary_path)
    if (
        summary.get("schema") != SUMMARY_SCHEMA
        or summary.get("mode") != mode
        or summary.get("evidence_stage") != evidence_stage_for_mode(mode)
    ):
        raise CampaignError("final summary semantic identity differs")
    current_summary = (_json_artifact_record(summary_path, summary, run_root)
                       if pending else artifact_record(summary_path, run_root))
    current_stages = _current_stage_seal_records(run_root, mode)
    if seal.get("start_manifest") != current_start_manifest:
        raise CampaignError("campaign start manifest changed after final aggregation")
    if seal.get("summary") != current_summary:
        raise CampaignError("final summary changed after it was sealed")
    if seal.get("stage_seals") != current_stages:
        raise CampaignError("completed-stage seals changed after final aggregation")
    sealed_records = {
        "start_manifest": current_start_manifest,
        "summary": current_summary,
        "stage_seals": current_stages,
    }
    if seal.get("sealed_records_sha256") != canonical_json_sha256(sealed_records):
        raise CampaignError("final summary seal digest differs")
    completed = [
        stage
        for stage in stage_order_for_mode(mode)
        if stage_complete_path(run_root, stage).exists()
    ]
    expected_status = (
        "complete"
        if len(completed) == len(stage_order_for_mode(mode))
        else "partial"
    )
    if summary.get("status") != expected_status:
        raise CampaignError("final summary completion status differs from sealed stages")
    if load_json(seal_path) != seal:
        raise CampaignError("final summary seal changed while verifying completion")
    if pending:
        write_json_new(summary_path, summary)
    return summary


def finalize(run_root: Path, start_manifest: Mapping[str, Any], mode: str) -> dict[str, Any]:
    on_disk_start_manifest, _ = authenticated_start_manifest(
        run_root,
        supplied_manifest=start_manifest,
    )
    start_manifest = on_disk_start_manifest
    final_path = final_summary_path(run_root)
    if final_path.exists() or final_summary_seal_path(run_root).exists():
        return verify_final_summary(run_root, start_manifest, mode)
    verified_stages = verify_declared_completed_stages(run_root, mode, start_manifest)
    if mode in {"development", "publication-final"}:
        require_campaign_state_unchanged(
            start_manifest,
            context="before final aggregation",
        )
    asset = asset_report_from_preflight(run_root, verify_seal=False)
    preflight_stage = (
        load_json(stage_complete_path(run_root, STAGE_PREFLIGHT))
        if STAGE_PREFLIGHT in verified_stages
        else None
    )
    asset_report_path = (
        run_root / str(preflight_stage.get("details", {}).get("asset_report"))
        if preflight_stage is not None
        else None
    )
    common = c1_denominator_summary(
        run_root, STAGE_C1_COMMON, verify_seal=False
    )
    condition = c1_denominator_summary(
        run_root, STAGE_C1_CONDITION, verify_seal=False
    )
    density = c1_denominator_summary(
        run_root, STAGE_C1_DENSITY, verify_seal=False
    )
    c2 = c2_denominator_summary(run_root, verify_seal=False)
    participant = participant_denominator_summary(run_root, verify_seal=False)
    product_full_suite_evidence = (
        require_product_full_suite_evidence(run_root, start_manifest)
        if mode == "publication-final"
        else None
    )
    final_git = git_record()
    final_files = file_records(source_paths())
    start_files = records_as_hash_map(start_manifest.get("source_files", []))
    end_files = records_as_hash_map(final_files)
    changed_files = sorted(
        path
        for path in set(start_files) | set(end_files)
        if start_files.get(path) != end_files.get(path)
    )
    present_groups = int(asset.get("present_sets", 0)) if asset else 0
    valid_groups = int(asset.get("valid_sets", 0)) if asset else 0
    truth_inputs = asset.get("truth_assets", {}) if asset else {}
    c1_processed = common.get("selected_groups") == 19 and common.get("unexecuted_tiffs") == 0
    c2_processed = c2.get("selected_groups") == 6 and c2.get("unexecuted_pairs") == 0
    processed_groups = (19 if c1_processed else 0) + (6 if c2_processed else 0)
    expected_stage = evidence_stage_for_mode(mode)
    child_stage_match = bool(
        (not common or common.get("evidence_stage") == expected_stage)
        and (not condition or condition.get("evidence_stage") == expected_stage)
        and (not density or density.get("evidence_stage") == expected_stage)
        and (not c2 or c2.get("evidence_stage") == expected_stage)
    )
    publication_integrity: bool | None = (
        None
        if mode != "publication-final"
        else bool(
            final_git.get("clean_including_untracked") is True
            and final_git.get("head") == start_manifest.get("git", {}).get("head")
            and final_git.get("tracked_diff_sha256")
            == start_manifest.get("git", {}).get("tracked_diff_sha256")
            and not changed_files
            and child_stage_match
            and product_full_suite_evidence is not None
            and product_full_suite_evidence.get(
                "publication_final_gate_satisfied"
            )
            is True
        )
    )
    execution_failures = sum(
        int(item.get("failed_tiffs", 0))
        for item in (common, condition, density)
    ) + int(c2.get("failed_pairs", 0))
    execution_unexecuted = sum(
        int(item.get("unexecuted_tiffs", 0))
        for item in (common, condition, density)
    ) + int(c2.get("unexecuted_pairs", 0))
    c2_metric_failures = int(
        c2.get("score_metric_outcomes", {}).get("failed_pair_metric_count", 0)
    )
    summary = {
        "schema": SUMMARY_SCHEMA,
        "mode": mode,
        "evidence_stage": expected_stage,
        "completed_utc": utc_now(),
        "status": (
            "complete"
            if set(verified_stages) == set(stage_order_for_mode(mode))
            else "partial"
        ),
        "evidence_interpretation": (
            "validation execution-integrity evidence from one clean, unchanged commit"
            if mode == "publication-final" and publication_integrity
            else (
                "development-pilot execution record; "
                "not publication-final execution evidence"
            )
        ),
        "planned_denominators": PLANNED_DENOMINATORS,
        "official_groups": {
            "planned": 25,
            "present": present_groups,
            "valid_inputs": valid_groups,
            "processed": processed_groups,
            "unprocessed": max(0, 25 - processed_groups),
            "all_25_present": present_groups == 25,
            "all_25_processed": processed_groups == 25,
        },
        "official_challenge1_truth_inputs": {
            "planned": int(truth_inputs.get("planned_truth_assets", 0)),
            "valid": int(truth_inputs.get("valid_truth_assets", 0)),
            "missing": int(truth_inputs.get("missing_truth_assets", 0)),
            "invalid": int(truth_inputs.get("invalid_truth_assets", 0)),
            "all_4_valid": bool(
                truth_inputs.get("complete") is True
                and int(truth_inputs.get("planned_truth_assets", 0)) == 4
                and int(truth_inputs.get("valid_truth_assets", 0)) == 4
            ),
        },
        "official_input_asset_report": (
            {
                "path": relative_to_run(asset_report_path, run_root),
                "sha256": sha256_file(asset_report_path),
            }
            if asset_report_path is not None and asset_report_path.is_file()
            else None
        ),
        "challenge1_common_all_groups": common,
        "challenge1_predeclared_condition_fit": condition,
        "challenge1_official_density": density,
        "challenge2_grid_five_rows": c2,
        "official_participant_reference_rescoring": participant,
        "product_full_suite_evidence": product_full_suite_evidence,
        "execution_overview": {
            "failed_analysis_items": execution_failures,
            "unexecuted_analysis_items": execution_unexecuted,
            "challenge2_failed_scientific_pair_metrics": c2_metric_failures,
            "all_required_analysis_items_successful": bool(
                mode != "preflight"
                and execution_failures == 0
                and execution_unexecuted == 0
                and c2_metric_failures == 0
                and processed_groups == 25
            ),
            "note": (
                "Challenge 1 counts TIFF jobs; Challenge 2 counts image pairs. "
                "The two units are not added to form an accuracy metric."
            ),
        },
        "publication_final_integrity_valid": publication_integrity,
        "child_evidence_stage_matches_campaign": child_stage_match,
        "source_files_unchanged_during_campaign": not changed_files,
        "git_head_and_tracked_diff_unchanged_during_campaign": (
            mode == "preflight"
            or (
                final_git.get("head") == start_manifest.get("git", {}).get("head")
                and final_git.get("tracked_diff_sha256")
                == start_manifest.get("git", {}).get("tracked_diff_sha256")
            )
        ),
        "changed_source_files": changed_files,
        "git_at_completion": final_git,
        "source_files_at_completion": final_files,
        "automatic_parameter_changes_from_results": False,
        "write_policy": "write-once; existing run roots and child outputs are never overwritten",
    }
    if mode == "publication-final" and publication_integrity is not True:
        raise CampaignError(
            "publication-final integrity failed; no final summary was written"
        )
    _write_final_summary_seal(run_root, mode, start_manifest, summary_payload=summary)
    return verify_final_summary(run_root, start_manifest, mode)


def create_start_manifest(
    run_root: Path,
    *,
    mode: str,
    asset_root: Path,
    participant_root: Path,
    n_workers: int,
    path_budget: Mapping[str, Any],
) -> dict[str, Any]:
    evidence_stage = evidence_stage_for_mode(mode)
    current_git = git_record()
    if mode == "publication-final":
        allowed, reasons = publication_gate(current_git)
        if not allowed:
            raise CampaignError("publication-final gate failed: " + "; ".join(reasons))
    manifest = {
        "schema": SCHEMA,
        "run_id": run_root.name,
        "mode": mode,
        "evidence_stage": evidence_stage,
        "started_utc": utc_now(),
        "run_root": str(run_root.resolve()),
        "asset_root": str(asset_root.resolve()),
        "participant_results_root": str(participant_root.resolve()),
        "stage_order": list(stage_order_for_mode(mode)),
        "planned_denominators": PLANNED_DENOMINATORS,
        "output_path_budget": require_output_path_budget_report(path_budget),
        "fixed_parameters": {
            "challenge1_common": "pilot profile with common preset",
            "challenge1_condition_fit_preset": "official_condition_fit_v1",
            "challenge1_condition_fit_sets": list(CONDITION_FIT_SETS),
            "challenge1_official_density_sets": list(OFFICIAL_DENSITY_SETS),
            "challenge2_stars": list(C2_STARS),
            "challenge2_subsets_px": list(C2_SUBSETS),
            "challenge2_strain_profile": "grid5",
            "challenge2_icgn_shape": C2_ICGN_SHAPE,
            "challenge1_requested_worker_count": n_workers,
            "challenge2_requested_worker_count": n_workers,
            "worker_count_interpretation": (
                "0 requests product hardware auto-detection; Challenge 2 records "
                "the resolved count for every raw pair"
            ),
            "selection_after_viewing_results": True,
            "selection_after_viewing_results_detail": (
                "After comparing first- and second-order results on Stars 5 and 6, "
                "we set challenge2_icgn_shape to quadratic for all six stars "
                "and all subset sizes on 2026-11-12. We also selected noise*L10^2 "
                "as the primary strain score for comparison with participating "
                "codes after seeing those results. This formula reproduces Fig. 13 "
                "of the Challenge 2 paper. L10 is the period at 90% amplitude "
                "recovery and noise is the strain standard deviation. This runner "
                "computes noise^2*L10 from Eq. (3) only. The separate SHINARI strain "
                "run (run_performance_strain.py) reports both noise*L10^2 and "
                "noise^2*L10. The rescoring of participating codes reports Eq. (3); "
                "its output lists each file's noise and L10, from which "
                "noise*L10^2 can be computed for strain."
            ),
        },
        "environment": environment_record(),
        "git": current_git,
        "source_files": file_records(source_paths()),
        "write_policy": "write-once run root; resume skips completed stages and never overwrites",
    }
    write_json_new(run_root / "run_manifest_start.json", manifest)
    return manifest


def resume_manifest(run_root: Path, mode: str | None) -> tuple[str, dict[str, Any]]:
    manifest, _ = authenticated_start_manifest(run_root)
    stored_mode = str(manifest.get("mode"))
    if mode is not None and mode != stored_mode:
        raise CampaignError(
            f"resume mode differs: requested={mode}, stored={stored_mode}"
        )
    if stored_mode not in {"preflight", "development", "publication-final"}:
        raise CampaignError(f"invalid stored campaign mode: {stored_mode}")
    if stored_mode == "publication-final":
        current_git = git_record()
        allowed, reasons = publication_gate(current_git)
        if not allowed:
            raise CampaignError("publication-final resume gate failed: " + "; ".join(reasons))
        if current_git.get("head") != manifest.get("git", {}).get("head"):
            raise CampaignError("publication-final resume requires the original Git commit")
        current_files = records_as_hash_map(file_records(source_paths()))
        stored_files = records_as_hash_map(manifest.get("source_files", []))
        if current_files != stored_files:
            raise CampaignError("publication-final resume source hashes differ from campaign start")
    if stored_mode == "development":
        require_campaign_state_unchanged(
            manifest,
            context="before development resume",
        )
    verify_declared_completed_stages(run_root, stored_mode, manifest)
    return stored_mode, manifest


def execute_campaign(
    run_root: Path,
    manifest: Mapping[str, Any],
    *,
    mode: str,
    asset_root: Path,
    participant_root: Path,
    n_workers: int,
) -> dict[str, Any]:
    evidence_stage = evidence_stage_for_mode(mode)
    for stage in stage_order_for_mode(mode):
        if mode in {"development", "publication-final"}:
            require_campaign_state_unchanged(
                manifest,
                context=f"before stage {stage}",
            )
        print(f"\n=== {stage_display(stage)} ===", flush=True)
        if stage != STAGE_PREFLIGHT and mode == "publication-final":
            require_product_full_suite_evidence(run_root, manifest)
        if stage == STAGE_PREFLIGHT:
            execute_preflight(run_root, asset_root, evidence_stage, n_workers)
        elif stage == STAGE_C1_COMMON:
            execute_c1_stage(
                run_root,
                stage,
                evidence_stage=evidence_stage,
                asset_root=asset_root,
                participant_root=participant_root,
                n_workers=n_workers,
                planned_tiffs=251,
                planned_comparisons=232,
                selected_sets=19,
                profile="pilot",
                preset="common",
                expected_sets=C1_ALL_SETS,
            )
        elif stage == STAGE_C1_CONDITION:
            execute_c1_stage(
                run_root,
                stage,
                evidence_stage=evidence_stage,
                asset_root=asset_root,
                participant_root=participant_root,
                n_workers=n_workers,
                planned_tiffs=125,
                planned_comparisons=116,
                selected_sets=9,
                profile="full",
                preset="official_condition_fit_v1",
                expected_sets=CONDITION_FIT_SETS,
            )
        elif stage == STAGE_C1_DENSITY:
            execute_c1_stage(
                run_root,
                stage,
                evidence_stage=evidence_stage,
                asset_root=asset_root,
                participant_root=participant_root,
                n_workers=n_workers,
                planned_tiffs=24,
                planned_comparisons=21,
                selected_sets=3,
                profile="full",
                preset="common",
                expected_sets=OFFICIAL_DENSITY_SETS,
            )
        elif stage == STAGE_C2_GRID5:
            execute_c2_stage(
                run_root,
                evidence_stage=evidence_stage,
                asset_root=asset_root,
                participant_root=participant_root,
                n_workers=n_workers,
            )
        elif stage == STAGE_PARTICIPANT:
            execute_participant_stage(
                run_root,
                evidence_stage=evidence_stage,
                asset_root=asset_root,
                participant_root=participant_root,
                n_workers=n_workers,
            )
        if mode in {"development", "publication-final"}:
            require_campaign_state_unchanged(
                manifest,
                context=f"after stage {stage}",
            )
    return finalize(run_root, manifest, mode)


def dry_run_payload(
    mode: str,
    stages: Sequence[str],
    *,
    asset_root: Path,
    participant_root: Path,
    n_workers: int,
    runs_root: Path = DEFAULT_RUNS_ROOT,
    run_root: Path | None = None,
    path_budget: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    validate_frozen_protocol()
    candidate_root = (
        Path(run_root)
        if run_root is not None
        else Path(runs_root) / new_run_id(mode)
    )
    budget = (
        dict(path_budget)
        if path_budget is not None
        else output_path_budget_report(candidate_root, stage_order_for_mode(mode))
    )
    current_git = git_record()
    gate_ok, gate_reasons = publication_gate(current_git)
    return {
        "schema": SCHEMA,
        "dry_run": True,
        "writes_performed": False,
        "mode": mode,
        "evidence_stage": evidence_stage_for_mode(mode),
        "selected_stages": list(stages),
        "candidate_run_root": str(Path(os.path.abspath(os.fspath(candidate_root)))),
        "output_path_budget": budget,
        "planned_denominators": PLANNED_DENOMINATORS,
        "automatic_parameter_changes_from_results": False,
        "publication_final_gate": {
            "required": mode == "publication-final",
            "currently_satisfied": gate_ok,
            "reasons": gate_reasons,
            "git": current_git,
        },
        "product_full_suite_gate": {
            "required": mode == "publication-final",
            "executed_by_dry_run": False,
            "will_run_during_preflight": mode == "publication-final",
            "analysis_starts_only_after_success": True,
            "command": (
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(PRODUCT_FULL_SUITE_SCRIPT),
                    "-Full",
                ]
                if mode == "publication-final"
                else None
            ),
        },
        "commands": {
            stage: command_plan(
                stage,
                evidence_stage=evidence_stage_for_mode(mode),
                asset_root=asset_root,
                participant_root=participant_root,
                run_root=candidate_root,
                attempt=1,
                n_workers=n_workers,
            )
            for stage in stages
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=("preflight", "development", "publication-final"),
        help=(
            "new campaign mode (default: development; omit with --resume). "
            "preflight checks the official inputs and runs the validation tests "
            "without analysis; development runs all stages as a pilot; "
            "publication-final needs a clean Git checkout and the full product tests"
        ),
    )
    parser.add_argument("--resume", type=Path, help="resume an existing write-once run root")
    parser.add_argument("--run-id", help="unique new directory name below --runs-root")
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=DEFAULT_RUNS_ROOT,
        help=(
            "parent of new run directories (default: work/runs); must be below "
            "work/ and separate from the input folders"
        ),
    )
    parser.add_argument(
        "--asset-root",
        type=Path,
        default=DEFAULT_ASSET_ROOT,
        help=(
            "folder with the official image ZIPs and Challenge 1 truth files "
            "(default: work/official_downloads); must be below work/; "
            "with --resume the stored value is used"
        ),
    )
    parser.add_argument(
        "--participant-root",
        type=Path,
        default=DEFAULT_PARTICIPANT_ROOT,
        help=(
            "folder with the 54 official participant result files (default: the "
            "participant Results folder under work/official_downloads); "
            "must be below work/; with --resume the stored value is used"
        ),
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=0,
        help=(
            "worker request for both challenges; 0 (default) uses product "
            "hardware auto-detection; with --resume the stored request is used"
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="print the fixed plan and write nothing")
    parser.add_argument(
        "--stage",
        action="append",
        choices=FULL_STAGE_ORDER,
        help="with --dry-run, show only this stage; may be repeated",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.n_workers < 0:
        raise CampaignError("--n-workers must be zero or positive")
    if args.resume and args.run_id:
        raise CampaignError("--resume and --run-id are mutually exclusive")
    if args.stage and not args.dry_run:
        raise CampaignError("--stage is inspection-only and requires --dry-run")
    mode = args.mode or (None if args.resume else "development")
    asset_root = require_below_work(args.asset_root, "asset root")
    participant_root = require_below_work(args.participant_root, "participant root")
    runs_root = require_below_work(args.runs_root, "runs root")
    require_output_separate_from_inputs(runs_root, asset_root, participant_root)
    validate_frozen_protocol()
    require_product_python()

    candidate_run_id: str | None = None
    candidate_run_root: Path | None = None
    candidate_path_budget: dict[str, Any] | None = None
    if not args.resume:
        assert mode is not None
        candidate_run_id = args.run_id or new_run_id(mode)
        if RUN_ID_RE.fullmatch(candidate_run_id) is None:
            raise CampaignError(
                "run-id must use 1-96 ASCII letters, digits, dot, underscore, or hyphen"
            )
        candidate_run_root = runs_root / candidate_run_id
        candidate_path_budget = output_path_budget_report(
            candidate_run_root,
            stage_order_for_mode(mode),
        )

    if not args.dry_run and candidate_path_budget is not None:
        # Fail before creating either the runs root or the write-once run root.
        require_output_path_budget_report(candidate_path_budget)

    if args.dry_run:
        if args.resume:
            raise CampaignError("--dry-run does not modify or resume an existing campaign")
        assert mode is not None
        assert candidate_run_root is not None
        assert candidate_path_budget is not None
        available = stage_order_for_mode(mode)
        stages = tuple(args.stage or available)
        invalid = [stage for stage in stages if stage not in available]
        if invalid:
            raise CampaignError(f"stages are outside mode {mode}: {invalid}")
        print(
            json.dumps(
                dry_run_payload(
                    mode,
                    stages,
                    asset_root=asset_root,
                    participant_root=participant_root,
                    n_workers=args.n_workers,
                    runs_root=runs_root,
                    run_root=candidate_run_root,
                    path_budget=candidate_path_budget,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.resume:
        run_root = require_below_work(args.resume, "resume run root")
        if not run_root.is_dir():
            raise CampaignError(f"resume run root does not exist: {run_root}")
        mode, manifest = resume_manifest(run_root, mode)
        asset_root = require_below_work(
            Path(str(manifest["asset_root"])), "stored asset root"
        )
        participant_root = require_below_work(
            Path(str(manifest["participant_results_root"])),
            "stored participant root",
        )
        require_output_separate_from_inputs(run_root, asset_root, participant_root)
        path_budget = require_resume_output_path_budget(
            run_root,
            mode,
            manifest,
        )
        fixed_parameters = manifest.get("fixed_parameters", {})
        c1_workers = int(
            fixed_parameters.get(
                "challenge1_requested_worker_count",
                fixed_parameters.get("n_workers", 0),
            )
        )
        c2_workers = int(
            fixed_parameters.get("challenge2_requested_worker_count", c1_workers)
        )
        if c1_workers != c2_workers:
            raise CampaignError(
                "stored Challenge 1 and Challenge 2 worker requests differ; "
                "this orchestrator expects one explicit request for both"
            )
        n_workers = c1_workers
    else:
        assert mode is not None
        assert candidate_run_id is not None
        assert candidate_run_root is not None
        assert candidate_path_budget is not None
        if mode == "publication-final":
            allowed, reasons = publication_gate(git_record())
            if not allowed:
                raise CampaignError(
                    "publication-final gate failed before creating a run root: "
                    + "; ".join(reasons)
                )
        runs_root.mkdir(parents=True, exist_ok=True)
        run_root = candidate_run_root
        run_root.mkdir(parents=False, exist_ok=False)
        path_budget = candidate_path_budget
        try:
            manifest = create_start_manifest(
                run_root,
                mode=mode,
                asset_root=asset_root,
                participant_root=participant_root,
                n_workers=args.n_workers,
                path_budget=candidate_path_budget,
            )
        except Exception:
            # The empty/new directory is intentionally retained as an audit
            # trace; write-once policy forbids silently reusing its name.
            raise
        n_workers = args.n_workers
    print(f"run_root={run_root}", flush=True)
    print(
        "max_path_chars="
        f"{path_budget['max_path_chars']}/{path_budget['windows_safe_limit_chars']} "
        f"headroom_chars={path_budget['headroom_chars']}",
        flush=True,
    )
    summary = execute_campaign(
        run_root,
        manifest,
        mode=mode,
        asset_root=asset_root,
        participant_root=participant_root,
        n_workers=n_workers,
    )
    print(json.dumps(summary["official_groups"], ensure_ascii=False, indent=2))
    print(f"summary={run_root / 'FINAL_SUMMARY.json'}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (CampaignError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
