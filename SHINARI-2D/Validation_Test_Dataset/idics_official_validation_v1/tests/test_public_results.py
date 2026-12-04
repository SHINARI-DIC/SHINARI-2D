from __future__ import annotations

import copy
import io
import json
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest


SUITE = Path(__file__).resolve().parents[1]
if str(SUITE) not in sys.path:
    sys.path.insert(0, str(SUITE))

import export_public_results as public
import run_official_validation as campaign


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "WORK_ROOT", tmp_path)
    root = tmp_path / "source-campaign"
    root.mkdir()
    _json(root / campaign.FINAL_SUMMARY_NAME, {"test": "synthetic final identity"})
    _json(root / campaign.FINAL_SUMMARY_SEAL_NAME, {"test": "synthetic seal identity"})
    c1 = {}
    children = {}
    for stage, groups in (
        (campaign.STAGE_C1_COMMON, campaign.C1_ALL_SETS),
        (campaign.STAGE_C1_CONDITION, campaign.CONDITION_FIT_SETS),
        (campaign.STAGE_C1_DENSITY, campaign.OFFICIAL_DENSITY_SETS),
    ):
        child = root / stage
        child.mkdir()
        children[stage] = child
        frames = []
        summaries = []
        for name in groups:
            frame_count = 21 if name == "sample1" else 2
            summaries.append({"set_name": name, "planned_comparison_count": frame_count - 1,
                              "success_comparison_count": frame_count - 1,
                              "failed_comparison_count": 0, "private_path": "C:/synthetic-private/input"})
            for index in range(frame_count):
                row = {"set_name": name, "frame_ordinal": index,
                       "is_reference_image": index == 0, "execution_status": "success",
                       "scoring_status": "success", "quantitatively_scored": index != 0,
                       "member_path": f"frame_{index:02d}.tif", "truth_u_px": 999,
                       "reference_frame": [[255]], "error": "C:/synthetic-private/failure",
                       "score": {"metric_family": "known_uniform_translation", "truth_u_px": 999,
                                 "u": {"mean_bias": 0.002, "rmse_valid_points": 0.01,
                                       "planned_point_count": 6, "valid_point_count": 5,
                                       "failed_point_count": 1, "truth_series": [777] * 30},
                                 "point_series": [666] * 30}}
                if name == "sample1" and index:
                    raw_path = child / f"raw_{index:02d}.npz"
                    x, y = np.meshgrid(np.arange(3.0), np.arange(2.0))
                    u = np.full((2, 3), index * 0.05, dtype=np.float32)
                    v = -u
                    u[0, 0] = np.nan
                    v[0, 0] = np.nan
                    fields = {"u": u, "v": v, "ref_x": x, "ref_y": y,
                              "correlation": np.full((2, 3), 0.999, dtype=np.float32),
                              "exx": np.zeros((2, 3)), "eyy": np.zeros((2, 3)),
                              "exy": np.zeros((2, 3))}
                    np.savez(raw_path, **fields)
                    row.update(raw_npz=raw_path.name, raw_npz_sha256=campaign.sha256_file(raw_path))
                frames.append(row)
        c1[stage] = {"set_summaries": summaries, "frame_scores": frames,
                     "settings_by_set": {name: {"method": "TplMatch", "subset_size": 41,
                                                  "step_size": 20, "strain_source": "grid",
                                                  "strain_window": 5, "update_reference": False,
                                                  "private": "C:/synthetic-private/preset"}
                                         for name in groups}}
    jobs, pairs = [], []
    for star in campaign.C2_STARS:
        for subset in campaign.C2_SUBSETS:
            jobs.append({"star": star, "subset_size": subset, "job_metric_valid": True,
                         "job_id": f"star{star}_subset{subset:03d}", "failure_codes": ["private C:/path"]})
            for pair in (("deformed",) if star in (1, 2) else ("deformed", "noise_floor")):
                pairs.append({"star": star, "subset_size": subset, "pair": pair,
                              "metric_valid": True, "metric_failure": None,
                              "true_amplitude": 999, "measured_series": [555] * 30})
    data = {"start": {"git": {"head": "a" * 40},
                      "environment": {"shinari_version": "1.0.0", "python_version": "3.14.1 (private build)",
                                      "python_executable": "C:/synthetic-private/python.exe"},
                      "source_files": [{"path": "src/version.py", "sha256": "a" * 64}]},
            "final": {"official_groups": {"planned": 25, "present": 25, "valid_inputs": 25,
                                             "processed": 25, "unprocessed": 0}},
            "c1": c1, "children": children,
            "c2": {"star_summaries": [{"star": star, "quantity": "displacement"}
                                      for star in campaign.C2_STARS],
                   "job_metrics": jobs, "pair_metrics": pairs},
            "c2_plan": {"jobs": [{"job_id": row["job_id"],
                                   "settings": {"subset_size": row["subset_size"],
                                                "strain_measure": "green_lagrange"}}
                                  for row in jobs]},
            "participant": {"coverage": {"expected_source_files": 54,
                                            "private": "C:/synthetic-private/CSV"},
                            "measures": {"displacement": {"planned_code_slots": 25,
                                                           "planned_settings_from_parsed_headers": 173,
                                                           "valid_settings": 173,
                                                           "code_summary_distribution": {"count": 24,
                                                                                         "median": 0.5,
                                                                                         "q1_linear": 0.4,
                                                                                         "rows": [444] * 30},
                                                           "codes": [{"data": [333] * 30}]}}}}
    return root, data


def test_projection_keeps_all_groups_and_drops_private_and_third_party_payloads(evidence):
    root, data = evidence
    result = public.build_public_payloads(data, root)
    encoded = json.dumps(result)
    assert "C:/synthetic-private" not in encoded
    assert "truth_u_px" not in encoded and "truth_series" not in encoded
    assert "point_series" not in encoded and "reference_frame" not in encoded
    assert "measured_series" not in encoded and '"codes"' not in encoded
    summary = result["summary.json"]
    expected_public_stages = {
        public.PUBLIC_C1_COMMON,
        campaign.STAGE_C1_CONDITION,
        campaign.STAGE_C1_DENSITY,
    }
    assert set(summary["challenge1"]) == expected_public_stages
    assert set(result["settings.json"]["challenge1"]) == expected_public_stages
    assert campaign.STAGE_C1_COMMON in data["c1"]
    assert campaign.STAGE_C1_COMMON not in summary["challenge1"]
    assert len(summary["challenge1"][public.PUBLIC_C1_COMMON]["groups"]) == 19
    assert len(summary["challenge2"]["stars"]) == 6
    assert len(summary["challenge2"]["conditions"]) == 36
    assert len(summary["challenge2"]["pairs"]) == 60
    assert "participant_comparison" not in summary
    assert "q1_linear" not in encoded
    assert result["provenance.json"]["environment"]["python_version"] == "3.14.1"
    assert result["provenance.json"]["full_execution_record_included"] is False


def test_failed_conditions_and_null_metrics_are_not_discarded(evidence):
    root, data = evidence
    frame = data["c1"][campaign.STAGE_C1_COMMON]["frame_scores"][1]
    frame.update(execution_status="failed", score=None, scoring_status="not_computed_execution_failure")
    pair = data["c2"]["pair_metrics"][0]
    pair.update(metric_valid=False, metric_failure="ValueError: C:/synthetic-private/input")
    result = public.build_public_payloads(data, root)["summary.json"]
    assert result["challenge1"][public.PUBLIC_C1_COMMON]["frames"][1]["failure_category"] == "analysis_failed"
    assert result["challenge1"][public.PUBLIC_C1_COMMON]["frames"][1]["metrics"] is None
    assert len(result["challenge2"]["pairs"]) == 60
    assert result["challenge2"]["pairs"][0]["failure_category"] == "metric_unavailable"


@pytest.mark.parametrize("value", ["C:/synthetic-private/input", "\\\\server\\share", "../escape", "/absolute"])
def test_relative_source_name_rejects_absolute_and_parent_paths(value):
    with pytest.raises(public.PublicExportError):
        public._relative_name(value)


def test_whitelisted_field_cannot_smuggle_a_path_or_series(evidence):
    root, data = evidence
    row = data["c1"][campaign.STAGE_C1_COMMON]["frame_scores"][1]
    row["score"]["u"]["mean_bias"] = "C:/synthetic-private/input"
    with pytest.raises(public.PublicExportError):
        public.build_public_payloads(data, root)
    row["score"]["u"]["mean_bias"] = [1, 2, 3]
    with pytest.raises(public.PublicExportError):
        public.build_public_payloads(data, root)


def test_missing_group_is_not_exported_as_full(evidence):
    root, data = evidence
    data["c1"][campaign.STAGE_C1_COMMON]["set_summaries"].pop()
    with pytest.raises(public.PublicExportError, match="19"):
        public.build_public_payloads(data, root)


def test_existing_and_overlapping_output_are_never_modified(evidence):
    root, _ = evidence
    existing = root.parent / "existing"
    existing.mkdir()
    sentinel = existing / "user-data.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        public.export_public_results(root, existing)
    assert sentinel.read_text() == "keep"
    with pytest.raises(public.PublicExportError, match="overlap"):
        public.export_public_results(root, root / "public")


def test_development_run_cannot_be_promoted(evidence):
    root, _ = evidence
    _json(root / "run_manifest_start.json", {"mode": "development"})
    with pytest.raises(public.PublicExportError, match="development"):
        public.read_verified_campaign(root)


def test_final_campaign_calls_existing_seal_verification_and_propagates_failure(evidence, monkeypatch):
    root, _ = evidence
    _json(root / "run_manifest_start.json", {"mode": "publication-final"})
    seen = []
    def reject(path, start, mode):
        seen.append((path, start, mode))
        raise campaign.CampaignError("tampered source seal")
    monkeypatch.setattr(campaign, "verify_final_summary", reject)
    with pytest.raises(campaign.CampaignError, match="tampered"):
        public.export_public_results(root, root.parent / "public")
    assert len(seen) == 1 and seen[0][2] == "publication-final"
    assert not (root.parent / "public").exists()


def test_sample1_project_has_only_numeric_results_and_preserves_nan_values(evidence):
    root, data = evidence
    output = root.parent / "project-output"
    output.mkdir()
    status = public.write_sample1_project(data, output)
    assert status["result_frame_count"] == 20
    assert status["reference_image_embedded"] is False
    assert status["numerical_storage"] == "product project format; float64 result fields"
    with zipfile.ZipFile(output / "sample1.dicproj") as project:
        assert set(project.namelist()) == {"project.json", "results.npz"}
        meta = json.loads(project.read("project.json"))
        assert meta["source_path"] == "Sample1"
        assert "C:/" not in json.dumps(meta)
        with np.load(io.BytesIO(project.read("results.npz")), allow_pickle=False) as arrays:
            assert set(arrays.files) == {"u", "v", "exx", "eyy", "exy", "grid_x", "grid_y", "correlation"}
            assert np.isnan(arrays["u"][0, 0, 0])
            assert arrays["u"].shape == (20, 2, 3)
            assert all(arrays[name].dtype == np.dtype(np.float64) for name in arrays.files)


@pytest.mark.parametrize("change", ["downcast", "tiny_drift"])
def test_sample1_readback_rejects_precision_loss_without_float32_rounding(evidence, monkeypatch, change):
    from src.core.io_handler import ProjectFile

    root, data = evidence
    original_load = ProjectFile.load

    def changed_load(cls, path):
        restored = original_load(path)
        first = restored.results[0]
        if change == "downcast":
            first.displacements = first.displacements.astype(np.float32)
        else:
            value = first.displacements[0, 1, 0]
            first.displacements[0, 1, 0] = np.nextafter(value, np.inf)
            assert np.float32(first.displacements[0, 1, 0]) == np.float32(value)
        return restored

    monkeypatch.setattr(ProjectFile, "load", classmethod(changed_load))
    output = root.parent / ("project-readback-" + change)
    output.mkdir()
    with pytest.raises(public.PublicExportError, match="read-back differs"):
        public.write_sample1_project(data, output)


def test_failed_sample1_is_not_replaced_by_a_successful_example(evidence):
    root, data = evidence
    data["c1"][campaign.STAGE_C1_COMMON]["frame_scores"][1]["execution_status"] = "failed"
    output = root.parent / "sample-failure"
    output.mkdir()
    sample1_project = public.write_sample1_project(data, output)
    assert sample1_project["status"] == "omitted_incomplete_sample1"
    assert not list(output.iterdir())
    report = public.render_readme({"sample1_project": sample1_project})
    assert "[sample1.dicproj](sample1.dicproj)" not in report
    assert "folder named Sample1 beside the project" not in report
    assert (
        "The Sample 1 worked example (common setting) is not included because the recorded series "
        "was incomplete."
    ) in report


def test_modified_sample1_raw_result_is_rejected(evidence):
    root, data = evidence
    row = data["c1"][campaign.STAGE_C1_COMMON]["frame_scores"][1]
    row["raw_npz_sha256"] = "f" * 64
    output = root.parent / "sample-tamper"
    output.mkdir()
    with pytest.raises(public.PublicExportError, match="changed"):
        public.write_sample1_project(data, output)


@pytest.mark.parametrize("guide_filename", ["PUBLIC_REPRODUCTION.md", "README.md"])
def test_complete_export_rechecks_seals_and_leaves_source_unchanged(evidence, monkeypatch, guide_filename):
    root, data = evidence
    guide_suite = root.parent / "guide-suite"
    guide_suite.mkdir()
    guide = guide_suite / guide_filename
    guide.write_text("# Re-evaluation guide\n", encoding="utf-8")
    _json(guide_suite / "source_catalog.json", {})
    _json(guide_suite / "challenge1_protocol.json", {})
    monkeypatch.setattr(campaign, "HERE", guide_suite)
    before = {path.relative_to(root): campaign.sha256_file(path) for path in root.rglob("*") if path.is_file()}
    calls = []
    def verified(path):
        assert path == root
        calls.append(path)
        return copy.deepcopy(data)
    monkeypatch.setattr(public, "read_verified_campaign", verified)
    monkeypatch.setattr(campaign, "product_version", lambda: "9.8.7")
    output = public.export_public_results(root, root.parent / "published")
    assert {path.name for path in output.iterdir()} == public.OUTPUT_FILES
    assert len(calls) == 2
    after = {path.relative_to(root): campaign.sha256_file(path) for path in root.rglob("*") if path.is_file()}
    assert before == after
    readme = (output / "README.md").read_text(encoding="utf-8")
    guide_match = re.search(r"\[re-evaluation guide\]\(([^)]+)\)", readme)
    assert guide_match is not None
    assert (output / guide_match.group(1)).resolve() == guide.resolve()
    assert (output / guide_match.group(1)).is_file()
    assert "Scores were calculated with SHINARI-2D 1.0.0" in readme
    assert "Adding GPU support in a later release" not in readme
    assert "not recalculated for SHINARI-2D 9.8.7" not in readme
    assert (output / "DATA_DICTIONARY.md").is_file()


def test_given_reevaluation_guide_link_is_used_as_written(evidence, monkeypatch, capsys):
    root, data = evidence
    _json(root.parent / "suite" / "source_catalog.json", {})
    _json(root.parent / "suite" / "challenge1_protocol.json", {})
    monkeypatch.setattr(campaign, "HERE", root.parent / "suite")
    monkeypatch.setattr(public, "read_verified_campaign", lambda _path: copy.deepcopy(data))
    monkeypatch.setattr(campaign, "product_version", lambda: "9.8.7")
    output = root.parent / "published-with-guide"
    assert public.main([
        str(root), "--output", str(output), "--reevaluation-guide", "../README.md",
    ]) == 0
    assert "Public numerical export complete" in capsys.readouterr().out
    readme = (output / "README.md").read_text(encoding="utf-8")
    assert "Use the [re-evaluation guide](../README.md) with separately obtained official images." in readme


@pytest.mark.parametrize("link", [
    "C:/suite/README.md", "c:README.md", "..\\README.md", "/suite/README.md",
    "file:///suite/README.md", "", "../READ ME.md", "../README.md)",
    "mailto:a@b.c", "data:text/html,x", "~/README.md", "..%5CREADME.md",
])
def test_unsafe_reevaluation_guide_link_is_rejected_before_reading_the_run(evidence, monkeypatch, link):
    root, _ = evidence
    def unexpected(_path):
        raise AssertionError("the run record must not be read for a rejected link")
    monkeypatch.setattr(public, "read_verified_campaign", unexpected)
    output = root.parent / "published-bad-guide"
    with pytest.raises(public.PublicExportError, match="relative path"):
        public.export_public_results(root, output, reevaluation_guide=link)
    assert not output.exists()


def test_second_seal_failure_never_publishes_partial_export(evidence, monkeypatch):
    root, data = evidence
    calls = []
    def verified(path):
        calls.append(path)
        if len(calls) == 2:
            raise campaign.CampaignError("evidence changed while exporting")
        return data
    monkeypatch.setattr(public, "read_verified_campaign", verified)
    with pytest.raises(campaign.CampaignError, match="changed"):
        public.export_public_results(root, root.parent / "unpublished")
    assert not (root.parent / "unpublished").exists()
    assert len(list(root.parent.glob(".idics-public-*"))) == 1


def _bundled_report(*, presentation_version=None):
    summary = json.loads((SUITE / "public_results/summary.json").read_text(encoding="utf-8"))
    provenance = json.loads((SUITE / "public_results/provenance.json").read_text(encoding="utf-8"))
    settings = json.loads((SUITE / "public_results/settings.json").read_text(encoding="utf-8"))
    return public.render_readme(
        summary,
        provenance=provenance,
        presentation_version=presentation_version or campaign.product_version(),
        settings=settings,
    )


def _markdown_table_after(text: str, marker: str) -> list[list[str]]:
    """Return the first Markdown table after *marker*, excluding its rule row."""

    tail = text.split(marker, 1)[1]
    table: list[list[str]] = []
    started = False
    for line in tail.splitlines():
        if line.startswith("|"):
            started = True
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                continue
            table.append(cells)
        elif started:
            break
    assert table, marker
    return table


def _all_markdown_table_rows(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        rows.append(cells)
    return rows


def _recursive_json_keys(value) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        keys.update(str(key) for key in value)
        for child in value.values():
            keys.update(_recursive_json_keys(child))
    elif isinstance(value, list):
        for child in value:
            keys.update(_recursive_json_keys(child))
    return keys


def _dictionary_definition_row(text: str, field: str, *required: str) -> list[str]:
    """Find a table row that defines *field* and contains its reading rules."""

    token = f"`{field}`"
    candidates = [
        row for row in _all_markdown_table_rows(text)
        if row and token in row[0]
    ]
    assert candidates, f"missing data-dictionary row for {field}"
    for row in candidates:
        definition = " ".join(row[1:]).casefold()
        if all(fragment.casefold() in definition for fragment in required):
            return row
    pytest.fail(f"{field} is not defined with {required!r}: {candidates!r}")


def test_checked_in_public_markdown_matches_the_current_renderer():
    summary = json.loads((SUITE / "public_results/summary.json").read_text(encoding="utf-8"))
    provenance = json.loads((SUITE / "public_results/provenance.json").read_text(encoding="utf-8"))
    settings = json.loads((SUITE / "public_results/settings.json").read_text(encoding="utf-8"))

    assert (SUITE / "public_results/README.md").read_text(encoding="utf-8") == public.render_readme(
        summary,
        provenance=provenance,
        presentation_version=campaign.product_version(),
        settings=settings,
    )
    assert (SUITE / "public_results/DATA_DICTIONARY.md").read_text(
        encoding="utf-8"
    ) == public.render_data_dictionary(provenance=provenance, settings=settings, summary=summary)


def _bundled_payloads():
    folder = SUITE / "public_results"
    return {
        name: json.loads((folder / name).read_text(encoding="utf-8"))
        for name in ("summary.json", "settings.json", "provenance.json")
    }


# Settings that the current runners record for every condition.
C1_RECORDED_SETTINGS = {
    "icgn_shape": "affine", "fixed_reference_carryover": False, "global_motion_comp": False,
    "adaptive_reference": False, "strain_measure": "engineering", "progressive_subset": False,
    "nmt_enabled": False,
}
C2_RECORDED_SETTINGS = {
    "icgn_shape": "quadratic", "strain_measure": "green_lagrange", "strain_profile": "grid5",
    "nmt_enabled": True,
}
RECORDED_SELECTION_NOTE = (
    "challenge2_icgn_shape was set to quadratic after first- and second-order "
    "results on Stars 5 and 6 had been compared"
)
OPTIONS_OFF = (
    "In Challenge 1, **Incremental initial guess**, **Global motion prediction**, and "
    "**Use progressive analysis** were off for every condition."
)
C2_OPTIONS_OFF = (
    "In Challenge 2, **Global motion prediction** and **Use progressive analysis** were off for "
    "every condition."
)
CARRYOVER_NOTE = (
    "**Incremental initial guess** keeps the reference image fixed, starts each image's search "
    "from the previous image's solution, and compares each point's motion with that of the "
    "surrounding points"
)
OLD_CARRYOVER_NOTE = (
    "**Incremental initial guess** keeps the reference image fixed and starts each image's search "
    "from the previous image's solution"
)
CARRYOVER_SEQUENTIAL_NOTE = CARRYOVER_NOTE + "; it is a different option from sequential update."
C2_CARRYOVER_NOTE = (
    "The Challenge 2 procedure does not use **Incremental initial guess**, and its settings have "
    "no entry for that option."
)
# Removed sentence: with the option on, the application also checks
# neighbours on the first image of a pair, so the option is not without effect.
OLD_C2_CARRYOVER_NOTE = (
    "Each Challenge 2 analysis matches one image pair, so **Incremental initial guess** has no "
    "previous solution to start from."
)
STANDARD_MODE_NOTE = (
    "The application's Standard Mode (the default) always uses **Incremental initial guess**; "
    "this benchmark did not, so each Challenge 1 fixed-reference result matches one target image "
    "to the reference independently of the other images. The effect of that difference on the "
    "scores was not measured."
)
DEFAULT_SHAPE_NOTE = (
    "The application's default **Shape function:** setting is **First order**; Challenge 2 used "
    "**Second order**."
)
# Form A: the record's sequential series never gain points from one image to the next.
SEQUENTIAL_UPDATE_NOTE = (
    "Sequential update still reports displacement from the first image of the series, accumulated "
    "across reference updates; a point that has no value in one image has none in the later images "
    "of that series. In the application, sequential update is **Incremental correlation**, "
    "available only in Lab Mode."
)
# Form B: the record does not support the persistence clause.
SEQUENTIAL_UPDATE_NOTE_B = (
    "Sequential update still reports displacement from the first image of the series, accumulated "
    "across reference updates. In the application, sequential update is **Incremental "
    "correlation**, available only in Lab Mode."
)
OLD_SEQUENTIAL_UPDATE_NOTE_END = "In the application it is **Incremental correlation**"
CONDITION_SPECIFIC_LINE = (
    "- **Challenge 1 condition-specific setting:** the recorded protocol changes the common "
    "setting per series: output spacing 5 px for Samples 3b and 11b; fixed reference and search "
    "radius 70 px for Samples 8 and 9; search radius 40 px for Samples 10, 11, and 13; fixed "
    "reference for Samples 12 and 17. Other settings equal the common setting."
)
CONDITION_SPECIFIC_GENERAL = (
    "- **Challenge 1 condition-specific setting:** the recorded protocol assigns settings per "
    "series; [settings.json](settings.json) gives each series' values."
)


def _new_shape_payloads():
    """The bundled numbers in the form that the current runners and exporter record.

    Keys that the runners now write are added where absent, keys that the
    exporter no longer writes are dropped, the correction state is derived as
    the exporter derives it, and the run identity hashes are synthetic, so no
    assertion depends on one particular run.
    """

    payloads = _bundled_payloads()
    summary, settings = payloads["summary.json"], payloads["settings.json"]
    provenance = payloads["provenance.json"]
    settings.pop("challenge1_effective_settings", None)
    for design in settings["challenge1"].values():
        for row in design.values():
            for key, value in C1_RECORDED_SETTINGS.items():
                row.setdefault(key, value)
    for row in settings["challenge2_settings_by_condition"].values():
        for key, value in C2_RECORDED_SETTINGS.items():
            row.setdefault(key, value)
    score = {
        "top_level_metrics_profile": public.UNCORRECTED_SCORING_PROFILE,
        "job_metrics": summary["challenge2"]["conditions"],
        "pair_metrics": summary["challenge2"]["pairs"],
    }
    (
        settings["correction_enabled"],
        settings["optional_correction_arrays_are_not_the_published_scoring_view"],
    ) = public._recorded_correction_state(settings["challenge1"], score)
    settings["parameters_selected_after_observing_results"] = True
    settings["parameters_selected_after_observing_results_detail"] = RECORDED_SELECTION_NOTE
    provenance.pop("challenge1_effective_settings_derivation", None)
    if "export_is_not_the_complete_private_audit_record" in provenance:
        provenance["full_execution_record_included"] = not provenance.pop(
            "export_is_not_the_complete_private_audit_record"
        )
    provenance["original_final_summary_sha256"] = "1" * 64
    provenance["original_final_seal_sha256"] = "2" * 64
    return payloads


def _render_new_shape(payloads=None):
    payloads = payloads or _new_shape_payloads()
    return public.render_readme(
        payloads["summary.json"], provenance=payloads["provenance.json"],
        presentation_version=campaign.product_version(), settings=payloads["settings.json"],
    )


def _c1_rows(settings):
    return [row for design in settings["challenge1"].values() for row in design.values()]


def test_compact_public_documents_have_working_contents_and_keep_json_details():
    report = _bundled_report()
    dictionary = public.render_data_dictionary()
    assert len(report.splitlines()) <= 110
    assert len(dictionary.splitlines()) <= 150
    for content in (report, dictionary):
        for label, anchor in re.findall(r"^- \[([^]]+)\]\(#([^)]+)\)$", content, re.M):
            assert label and f"## {label}" in content
            assert anchor == re.sub(r"[^a-z0-9 -]", "", label.casefold()).replace(" ", "-")
    for name in ("summary.json", "settings.json", "provenance.json", "DATA_DICTIONARY.md"):
        assert f"]({name})" in report
        assert (SUITE / "public_results" / name).is_file()
    assert "every released result row" in report
    assert "No numerical pass/fail threshold was set" in report
    assert "excellent" not in report.casefold()


def test_report_preserves_strengths_weaknesses_coverage_and_scope():
    report = _bundled_report()
    for value in (
        "maximum vector RMSE 0.00241 px",
        "maximum vector RMSE 0.160 px",
        "11,501 / 11,520 point-comparisons",
        "11,421 / 11,520 point-comparisons",
        "2,436 / 173,400 (1.40%)",
        "100,996 / 173,400 (58.24%)",
        "51,125 / 51,300 point-comparisons were valid",
        "477 valid points (0.93% of planned point-comparisons)",
        "94,810 of 94,812 planned central-row points in the deformed images",
        "71,206 of 71,208 in the undeformed noise-floor images",
        "36 of 36 subset conditions",
        "0 gave only a lower bound",
    ):
        assert value in report
    assert "No pointwise truth is available, so this is a coverage comparison" in report
    assert "not independent specimens" in report
    assert (
        "Raw point arrays (other than those in the Sample 1 worked example below) and the full "
        "execution record are not included."
    ) in report


def test_report_keeps_designs_and_scientific_units_distinct():
    report = _bundled_report()
    assert "one common numerical setting for 19 image series" in report
    assert "condition-specific setting" in report
    assert "dense-grid setting for Samples 14–16" in report
    assert "- **Challenge 1 dense-grid setting:** output spacing 5 px for Samples 14–16" in report
    assert "| Case | Design | Recorded result |" in report
    assert "| Displacement step, Sample 3b | Common setting |" in report
    assert "| Known sinusoidal field, Sample 14 | Dense grid |" in report
    assert "saved strain arrays with the official commanded strain fields" in report
    assert "Challenge 2 strain is Green–Lagrange strain" in report
    assert "Displacement, Star 5" in report
    assert "Strain, Star 6" in report
    assert "0.336 px²" in report
    assert "0.0000285 strain²·px" in report
    assert "same quantity and image group" in report
    assert "Sample 14 spatial resolution is withheld" in report
    assert "values published in Table 6 of reference [1] differ from" in report
    assert "not an official iDICs metric" in report
    assert report.count("not an official iDICs metric") == 1


def test_report_and_dictionary_name_what_each_count_and_flag_means():
    report = _bundled_report()
    assert "5 steps with known truth values; maximum absolute step bias" in report
    assert "135 / 146 target-image comparisons with known truth values were scored" in report
    assert "truth-assigned" not in report
    assert (
        "(sequential update) for Samples 8, 9, 12, 13, and 17; the recorded protocol assigns the "
        "choice per series."
    ) in report
    assert "a fixed degree-12 polynomial fit first recovers 90%" in report
    assert "| Noisy group | Mean of three lowest exact MEIs | Subset conditions with exact MEI / planned |" in report

    dictionary = public.render_data_dictionary()
    assert "for a pair, `failure_category` is then `metric_unavailable`" in dictionary
    assert "`gross_error_fraction_of_planned` divides this count by all planned points" in dictionary
    assert (
        "divide by that pair's planned central-row points (`nominal_roi_subset_point_count`)"
    ) in dictionary
    assert "SHA-256 hashes of the analysis-time `challenge1_protocol.json` and" in dictionary
    assert "by a fixed degree-12 polynomial fit" in dictionary


def test_report_numbers_follow_changed_summary_without_mutating_it():
    payloads = _bundled_payloads()
    summary = payloads["summary.json"]
    original = copy.deepcopy(summary)
    row = next(
        row for row in summary["challenge1"][public.PUBLIC_C1_COMMON]["frames"]
        if row.get("set_name") == "sample1" and row.get("is_reference_image") is False
    )
    row["metrics"]["vector_rmse_official_planned_denominator_px"] = 0.2
    report = public.render_readme(summary)
    assert "maximum vector RMSE 0.200 px" in report
    assert "maximum vector RMSE 0.00241 px" not in report
    assert original["challenge1"][public.PUBLIC_C1_COMMON]["frames"][1]["metrics"] != row["metrics"]


def test_missing_metric_is_not_presented_as_a_complete_series():
    summary = _bundled_payloads()["summary.json"]
    row = next(
        row for row in summary["challenge1"][public.PUBLIC_C1_COMMON]["frames"]
        if row.get("set_name") == "sample1" and row.get("is_reference_image") is False
    )
    row["metrics"]["vector_rmse_official_planned_denominator_px"] = None
    report = public.render_readme(summary)
    assert "Low-noise translation, Sample 1 | Common setting | maximum vector RMSE not available" in report
    assert "maximum vector RMSE 0.00241 px" not in report

    dense = next(
        row for row in summary["challenge1"][campaign.STAGE_C1_DENSITY]["frames"]
        if row.get("set_name") == "sample14" and row.get("is_reference_image") is False
    )
    dense["metrics"]["strain_exx"]["rmse_official_planned_denominator"] = None
    report = public.render_readme(summary)
    assert "horizontal strain RMSE not available" in report
    assert "do not contain every result needed to describe it as scored" in report


def test_rotation_angle_error_is_reported_with_the_formula_offset():
    """The per-point angle formula is offset even for an exact rigid rotation.

    A point at distance r from the center moves by the chord 2·r·sin(θ/2), so
    atan(|d|/r) returns atan(2·sin(θ/2)), not θ.  The recorded Sample 8 mean
    angle errors follow that offset, so the documents must not leave -0.112°
    to be read as DIC rotation error.
    """

    import challenge1_core as core

    # Error-free displacement of an exact 10° rotation about (256, 256) px,
    # in the scorer's own truth convention, still scores about -0.112°.
    ref_y, ref_x = np.meshgrid(
        np.arange(36.0, 477.0, 20.0), np.arange(36.0, 477.0, 20.0), indexing="ij",
    )
    theta = math.radians(10.0)
    dx, dy = ref_x - 256.0, ref_y - 256.0
    exact = {
        "ref_x": ref_x,
        "ref_y": ref_y,
        "u": (math.cos(theta) - 1.0) * dx + math.sin(theta) * dy,
        "v": -math.sin(theta) * dx + (math.cos(theta) - 1.0) * dy,
    }
    for name in ("exx", "eyy", "exy"):
        exact[name] = np.zeros_like(ref_x)
    exact["correlation"] = np.ones_like(ref_x)
    scored = core.score_rotation(exact, {"truth_rotation_deg": 10.0})
    formula_offset = math.degrees(math.atan(2.0 * math.sin(theta / 2.0))) - 10.0
    assert formula_offset == pytest.approx(-0.112036, abs=1e-6)
    assert scored["vector_displacement_rmse_official_planned_denominator_px_supplementary"] == (
        pytest.approx(0.0, abs=1e-12)
    )
    assert scored["official_pointwise_angle"]["angle_error_mean_deg"] == pytest.approx(
        formula_offset, abs=1e-9
    )

    summary = _bundled_payloads()["summary.json"]
    common = summary["challenge1"][public.PUBLIC_C1_COMMON]
    rows = [
        row for row in common["frames"]
        if row["set_name"] == "sample8" and row["is_reference_image"] is False
    ]
    assert len(rows) == 10
    known_angles = []
    for row in rows:
        angle = row["metrics"]["official_pointwise_angle"]
        known = angle["measured_angle_mean_deg"] - angle["angle_error_mean_deg"]
        offset = math.degrees(math.atan(2.0 * math.sin(math.radians(known) / 2.0))) - known
        assert angle["angle_error_mean_deg"] == pytest.approx(offset, abs=5e-4)
        known_angles.append(round(known))
    assert sorted(known_angles) == list(range(1, 11))

    report = _bundled_report()
    assert (
        "point-mean angle error at the stated target angle (measured minus known) -0.112°, where an "
        "exact 10° rotation would score -0.112° under the official angle formula (see below); valid "
        "523 / 576 points"
    ) in report
    note = next(line for line in report.splitlines() if "atan(2·sin(θ/2))" in line)
    assert "official per-point angle formula atan(|d|/r)" in note
    assert "At 10° this formula offset is -0.112° and is not DIC error" in note
    assert "differs from it by 0.0000599°" in note

    dictionary = public.render_data_dictionary()
    definition = _dictionary_definition_row(
        dictionary, "angle_error_mean_deg",
        "atan(hypot(u, v) / r)", "atan(2·sin(θ/2)) − θ", "-0.112° at 10°",
        "not a measurement error",
    )
    assert "`measured_angle_mean_deg`" in definition[0]

    # Without a complete rotation record, no offset value is stated.
    del rows[-1]["metrics"]["official_pointwise_angle"]["angle_error_mean_deg"]
    incomplete = public.render_readme(summary)
    assert "point-mean angle error at the stated target angle (measured minus known) -0.112°" not in incomplete
    assert "under the official angle formula (see below)" not in incomplete
    note = next(line for line in incomplete.splitlines() if "atan(2·sin(θ/2))" in line)
    assert "-0.112" not in note
    assert "is not DIC error" in note


def test_rotation_cell_takes_its_second_value_from_the_formula_offset_not_the_recorded_error():
    payloads = _new_shape_payloads()
    common = payloads["summary.json"]["challenge1"][public.PUBLIC_C1_COMMON]
    rows = [
        row for row in common["frames"]
        if row["set_name"] == "sample8" and row["is_reference_image"] is False
    ]
    angle = max(
        (row["metrics"]["official_pointwise_angle"] for row in rows),
        key=lambda item: abs(item["measured_angle_mean_deg"] - item["angle_error_mean_deg"]),
    )
    known = angle["measured_angle_mean_deg"] - angle["angle_error_mean_deg"]
    assert known == pytest.approx(10.0, abs=1e-6)
    # The recorded error moves to -0.2 while the known angle stays at 10 degrees.
    angle["angle_error_mean_deg"] = -0.2
    angle["measured_angle_mean_deg"] = known - 0.2
    report = _render_new_shape(payloads)
    assert (
        "point-mean angle error at the stated target angle (measured minus known) -0.200°, where an "
        "exact 10° rotation would score -0.112° under the official angle formula (see below); valid "
        "523 / 576 points"
    ) in report
    note = next(line for line in report.splitlines() if "atan(2·sin(θ/2))" in line)
    assert "At 10° this formula offset is -0.112° and is not DIC error" in note
    assert "differs from it by -0.0880°" in note


def test_incomplete_declared_series_does_not_publish_partial_sample1_rmse():
    summary = _bundled_payloads()["summary.json"]
    frames = summary["challenge1"][public.PUBLIC_C1_COMMON]["frames"]
    frames.remove(next(
        row for row in frames
        if row.get("set_name") == "sample1" and row.get("is_reference_image") is False
    ))
    report = public.render_readme(summary)
    assert "Low-noise translation, Sample 1 | Common setting | maximum vector RMSE not available" in report
    assert "maximum vector RMSE 0.00241 px" not in report


def test_tradeoff_and_mei_are_withheld_when_required_rows_are_missing():
    summary = _bundled_payloads()["summary.json"]
    conditions = summary["challenge2"]["conditions"]
    conditions.remove(next(
        row for row in conditions if row.get("star") == 5 and row.get("subset_size") == 9
    ))
    report = public.render_readme(summary)
    assert "At least one field lacks rows for all six subset sizes" in report
    assert "| Displacement, Star 5 | not available | not available |" in report
    assert "large-value diagnostic count could not be totaled" in report
    assert "0.345 px²" not in report


def test_bound_only_endpoint_is_labeled_and_not_called_an_exact_tradeoff():
    summary = _bundled_payloads()["summary.json"]
    endpoint = next(
        row for row in summary["challenge2"]["conditions"]
        if row.get("star") == 5 and row.get("subset_size") == 9
    )
    endpoint["spatial_resolution_status"] = "right_censored_beyond_measured_period_range"
    report = public.render_readme(summary)
    assert "lower bound" in report
    assert "At least one row lacks an exact recovery period" in report
    assert "Across all six tested subset sizes" not in report


def test_settings_and_provenance_statements_follow_the_supplied_files():
    payloads = _bundled_payloads()
    settings = payloads["settings.json"]
    report = public.render_readme(
        payloads["summary.json"], settings=settings,
        provenance=payloads["provenance.json"], presentation_version="1.1.11",
    )
    assert "subset 41 px, output spacing 20 px, search radius 20 px" in report
    assert "optional outlier-corrected values were not used" in report
    assert settings["correction_enabled"] is False
    assert settings["optional_correction_arrays_are_not_the_published_scoring_view"] is True
    assert any(row["nmt_enabled"] for row in settings["challenge2_settings_by_condition"].values())
    assert "Scores were calculated with SHINARI-2D 1.28.6" in report
    assert "Adding GPU support in a later release" not in report
    assert "not recalculated for SHINARI-2D 1.1.11" not in report

    first = next(iter(settings["challenge1"][public.PUBLIC_C1_COMMON].values()))
    first.update(subset_size=73, use_gpu=True)
    changed = public.render_readme(payloads["summary.json"], settings=settings)
    assert "subset 41 px, 73 px" in changed
    assert "GPU analysis off, on" in changed
    first.pop("use_gpu")
    unknown = public.render_readme(payloads["summary.json"], settings=settings)
    assert "GPU analysis not available" in unknown


GRID_CAUSE = (
    "These analyses ran to completion, but the common-setting output grid (20 px spacing) did "
    "not cover the official 5 px evaluation grid."
)
OTHER_SPACING_GRID_CAUSE = (
    "These analyses ran to completion, but the common-setting output grid (20 px spacing) did "
    "not cover the official evaluation grid (10 px spacing in the dense-grid design)."
)
GENERAL_UNAVAILABLE_CAUSE = "consult each row's status"
NO_INFERRED_CAUSE = (
    "The unavailable rows and their execution states remain in summary.json; this report does not "
    "infer a cause that is absent from the supplied record."
)


def _first_target_frame(summary, design, name):
    return next(
        row for row in summary["challenge1"][design]["frames"]
        if row["set_name"] == name and row["is_reference_image"] is False
    )


@pytest.mark.parametrize("change", [
    None, "other_dense_spacing", "same_spacing", "finer_common_spacing", "dense_score_failed",
    "unavailable_outside_dense_grid", "analysis_failed", "spacing_unrecorded",
])
def test_unavailable_common_scores_name_the_grid_cause_only_when_recorded(change):
    payloads = _new_shape_payloads()
    summary, settings = payloads["summary.json"], payloads["settings.json"]
    unavailable = [
        row for row in summary["challenge1"][public.PUBLIC_C1_COMMON]["frames"]
        if row["is_reference_image"] is False and row["quantitatively_scored"] is True
        and row["scoring_status"] != "success"
    ]
    assert {row["set_name"] for row in unavailable} == {"sample14", "sample15"}
    if change == "other_dense_spacing":
        for name in ("sample14", "sample15"):
            settings["challenge1"][campaign.STAGE_C1_DENSITY][name]["step_size"] = 10
    elif change == "same_spacing":
        settings["challenge1"][campaign.STAGE_C1_DENSITY]["sample15"]["step_size"] = 20
    elif change == "finer_common_spacing":
        for name in ("sample14", "sample15"):
            settings["challenge1"][public.PUBLIC_C1_COMMON][name]["step_size"] = 1
    elif change == "dense_score_failed":
        _first_target_frame(summary, campaign.STAGE_C1_DENSITY, "sample14")["scoring_status"] = "failed"
    elif change == "unavailable_outside_dense_grid":
        _first_target_frame(summary, public.PUBLIC_C1_COMMON, "sample1")["scoring_status"] = "failed"
        # Keep the group count in step with the frame rows, as a run record would.
        next(
            row for row in summary["challenge1"][public.PUBLIC_C1_COMMON]["groups"]
            if row["set_name"] == "sample1"
        )["successfully_scored_quantitative_condition_count"] -= 1
    elif change == "analysis_failed":
        unavailable[0]["execution_status"] = "failed"
    elif change == "spacing_unrecorded":
        settings["challenge1"][public.PUBLIC_C1_COMMON]["sample14"].pop("step_size")
    report = _render_new_shape(payloads)
    if change is None:
        assert GRID_CAUSE in report
        assert GENERAL_UNAVAILABLE_CAUSE not in report
    elif change == "other_dense_spacing":
        assert OTHER_SPACING_GRID_CAUSE in report
        assert "official 5 px evaluation grid" not in report
    else:
        assert "did not cover the official" not in report
        if change != "analysis_failed":
            assert GENERAL_UNAVAILABLE_CAUSE in report
    assert "published and officially recomputed reference values disagree" not in report


def test_data_dictionary_explains_hierarchy_units_status_and_denominators():
    dictionary = public.render_data_dictionary()
    for heading in (
        "## Common rules",
        "## Challenge 1 results",
        "## Challenge 2 results",
        "## Settings and provenance",
        "## Worked project",
    ):
        assert heading in dictionary
    for key in (
        "c1-common-setting", "c1-condition-fit", "c1-official-density",
        "planned_comparison_count", "rmse_official_planned_denominator",
        "requested_range_finite_density", "l10_px", "spatial_resolution_status",
        "noise_sample_std_ddof1", "mei", "gross_error_count",
        "official_mean_three_lowest_mei", "exporter_sha256",
    ):
        assert f"`{key}`" in dictionary
    assert "missing points add no squared-error term" in dictionary.casefold()
    assert "planned-point denominator" in dictionary
    assert "not an official iDICs metric" in dictionary
    assert "not a certification" in dictionary
    assert "`summary.json → sample1_project → status`" in dictionary
    assert "`included_without_images`" in dictionary
    assert "`omitted_incomplete_sample1`" in dictionary
    assert "`sample14_spatial_resolution_not_validated`" in dictionary
    assert "result report for any recorded reason" in dictionary
    for previous_run_detail in ("19 paired", "11,520", "11,501", "officially recomputed"):
        assert previous_run_detail not in dictionary


def test_dictionary_field_descriptions_match_bundled_json():
    payloads = _bundled_payloads()
    actual_keys = set().union(*(_recursive_json_keys(value) for value in payloads.values()))
    dictionary = public.render_data_dictionary()
    for field in (
        "planned_comparison_count", "rmse_official_planned_denominator",
        "requested_range_finite_density", "noise_sample_std_ddof1",
        "mei", "gross_error_count", "official_mean_three_lowest_mei",
    ):
        assert field in actual_keys
        _dictionary_definition_row(dictionary, field)
    for field in (
        "search_range", "parameters_selected_after_observing_results",
        "exporter_sha256", "original_campaign_is_not_modified",
    ):
        assert field in actual_keys
        assert f"`{field}`" in dictionary


def test_dictionary_distinguishes_reference_row_from_truth_scoring():
    summary = _bundled_payloads()["summary.json"]
    common = summary["challenge1"][public.PUBLIC_C1_COMMON]
    sample1 = next(row for row in common["groups"] if row["set_name"] == "sample1")
    reference = next(
        row for row in common["frames"]
        if row["set_name"] == "sample1" and row["is_reference_image"]
    )
    assert sample1["nominal_requested_subset_point_count"] == 12_096
    assert sample1["finite_subset_point_count"] == 12_077
    assert reference["nominal_requested_subset_point_count"] == 576
    dictionary = public.render_data_dictionary()
    assert "excluded from truth-error scoring" in dictionary
    assert "group-level requested and finite\npoint counts include it" in dictionary


def test_dictionary_does_not_equate_null_metric_with_absent_truth():
    common = _bundled_payloads()["summary.json"]["challenge1"][public.PUBLIC_C1_COMMON]
    failed = next(
        row for row in common["frames"]
        if row["set_name"] == "sample14" and row["is_reference_image"] is False
    )
    assert failed["quantitatively_scored"] is True
    assert failed["scoring_status"] == "failed"
    assert failed["metrics"] is None
    dictionary = public.render_data_dictionary()
    assert "a truth-assigned frame\ncan still have `metrics = null` when scoring fails" in dictionary


def test_dictionary_missing_value_rule_matches_bundled_worked_project():
    # Only u and v mark unavailable positions; strain and correlation hold
    # finite placeholders there, so filtering those arrays by NaN is wrong.
    with zipfile.ZipFile(SUITE / "public_results/sample1.dicproj") as project:
        with np.load(io.BytesIO(project.read("results.npz")), allow_pickle=False) as arrays:
            fields = {name: np.array(arrays[name]) for name in arrays.files}
    missing = np.isnan(fields["u"])
    assert np.array_equal(missing, np.isnan(fields["v"]))
    assert int(missing.sum()) == 19 and fields["u"].size == 11_520
    for name in ("exx", "eyy", "exy", "correlation", "grid_x", "grid_y"):
        assert np.isfinite(fields[name]).all(), name
    assert np.all(fields["correlation"][missing] == 0.0)
    dictionary = public.render_data_dictionary()
    assert "a point is unavailable when `u` or `v` is non-finite" in dictionary
    assert (
        "Other arrays can hold\nfinite values at unavailable positions, and strain values there "
        "can look like valid ones; those values are **not measurements**."
    ) in dictionary
    assert "finite placeholders at unavailable positions" not in dictionary
    assert "require both `u` and `v` to be finite" in dictionary


def test_projection_self_contains_diagnostic_thresholds_without_empty_raw_counter(evidence):
    root, data = evidence
    frame = data["c1"][campaign.STAGE_C1_COMMON]["frame_scores"][1]
    frame["score"]["all_output_pointwise_diagnostic"] = {
        "gross_error_threshold_px": 0.1,
        "gross_error_count": 2,
    }
    data["c2"]["job_metrics"][0].update(
        gross_error_count=2,
        raw_gross_error_count=123,
    )
    result = public.build_public_payloads(data, root)["summary.json"]
    projected_frame = result["challenge1"][public.PUBLIC_C1_COMMON]["frames"][1]
    assert projected_frame["metrics"]["all_output_pointwise_diagnostic"]["gross_error_threshold_px"] == 0.1
    assert result["challenge2"]["pairs"][0]["true_amplitude"] == 999
    assert result["challenge2"]["conditions"][0]["gross_error_count"] == 2
    assert "raw_gross_error_count" not in result["challenge2"]["conditions"][0]


def test_sample1_range_keeps_reference_and_all_twenty_comparisons(evidence):
    from src.core.io_handler import ProjectFile

    root, data = evidence
    original = copy.deepcopy(data["c1"])
    output = root.parent / "range-output"
    output.mkdir()
    status = public.write_sample1_project(data, output)
    project = ProjectFile.load(str(output / "sample1.dicproj"))
    assert project.preset["frame_start"] == 0
    assert project.preset["frame_end"] == 21
    assert project.preset["frame_step"] == 1
    assert not project.preset.get("ref_avg_enabled", False)
    assert project.source_path == status["source_relative_folder"] == "Sample1"
    assert project.source_mode == "folder"
    assert project.reference_frame is None
    assert len(project.results) == 20
    assert len(status["official_images"]) == 21
    assert data["c1"] == original


def test_sample1_synthetic_images_relink_beside_project_and_match_first_last(evidence, monkeypatch):
    from PIL import Image
    from src.core.io_handler import ImageLoader, ProjectFile
    from src.gui.app_window import MainWindow

    root, data = evidence
    output = root.parent / "relink-output"
    output.mkdir()
    status = public.write_sample1_project(data, output)
    project_path = output / "sample1.dicproj"
    project = ProjectFile.load(str(project_path))
    folder = output / status["source_relative_folder"]
    folder.mkdir()
    for index, name in enumerate(status["official_images"]):
        Image.fromarray(np.full((32, 32), 100 + index, dtype=np.uint8)).save(folder / name)
    monkeypatch.chdir(root)
    resolved = MainWindow._resolve_source_path(None, project.source_path, str(project_path))
    assert resolved == folder
    loader = ImageLoader(str(resolved), start=project.preset["frame_start"],
                         end=project.preset["frame_end"], step=project.preset["frame_step"],
                         folder_order=project.preset["source_file_order"])
    try:
        assert loader.total_frames() == 21
        assert np.all(loader.get_frame(0) == 100)
        for result_index in (0, 19):
            source_index = result_index + 1
            assert np.all(loader.get_frame(source_index) == 100 + source_index)
            assert float(project.results[result_index].u[0, 1]) == pytest.approx(source_index * 0.05)
        assert loader.get_frame(21) is None
    finally:
        loader.close()


def test_sample1_report_explains_image_free_worked_example():
    text = _bundled_report()
    assert "image-free numerical worked example" in text
    assert "folder named Sample1 beside the project" in text
    assert "its first image is the reference" in text
    assert "[re-evaluation guide](../README.md)" in text


def test_report_does_not_promise_byte_identical_reproduction_of_recorded_results():
    text = _bundled_report()
    paragraph = next(line for line in text.splitlines() if line.startswith("Use the [re-evaluation guide]"))
    assert (
        "A new run evaluates the release it is run on and writes its own records; it does not "
        "recreate the files in this folder byte for byte. Raw point arrays (other than those in the "
        "Sample 1 worked example below) and the full execution record are not included."
    ) in paragraph
    assert "separately obtained official images" in paragraph
    # The paragraph names no release; the analysis version is stated once, from provenance.
    assert re.search(r"\d+\.\d+\.\d+", paragraph) is None
    assert "original" not in paragraph and "chosen" not in paragraph


def test_report_and_dictionary_state_reference_matching_and_null_rules_from_the_data():
    payloads = _bundled_payloads()
    settings = payloads["settings.json"]
    challenge1 = settings["challenge1"]
    sequential = {
        stage: sorted(name for name, row in rows.items() if row["reference_policy"] == "sequential")
        for stage, rows in challenge1.items()
    }
    assert sequential[public.PUBLIC_C1_COMMON] == ["sample12", "sample13", "sample17", "sample8", "sample9"]
    assert sequential["c1-condition-fit"] == ["sample13"]
    rows = [row for stage in challenge1.values() for row in stage.values()]
    rows += list(settings["challenge2_settings_by_condition"].values())
    assert {(row["method"], row["subpixel_method"], row["icgn_interp"]) for row in rows} == {
        ("TplMatch", "icgn", "bspline5")
    }
    report = _bundled_report()
    assert "(sequential update) for Samples 8, 9, 12, 13, and 17" in report
    assert SEQUENTIAL_UPDATE_NOTE in report  # the bundled record gives form A
    assert CONDITION_SPECIFIC_LINE in report
    assert "(IC-GN) subpixel refinement and fifth-order B-spline interpolation" in report
    assert "search radius 4 px per axis" in report
    # Application defaults are not recorded by the run, so the report makes no claim about them.
    assert "application defaults" not in report

    challenge2 = payloads["summary.json"]["challenge2"]
    exact_status = "exact_upward_crossing_observed"
    censored_status = "right_censored_beyond_measured_period_range"
    status_counts = {exact_status: 0, censored_status: 0}
    for row in challenge2["conditions"]:
        status = row["spatial_resolution_status"]
        where = (row["star"], row["subset_size"], status)
        if status == exact_status:
            value = row["l10_px"]
            assert isinstance(value, (int, float)) and not isinstance(value, bool), where
            assert math.isfinite(value), where
        else:
            assert row["l10_px"] is None, where
        status_counts[status] = status_counts.get(status, 0) + 1
    assert status_counts == {exact_status: 36, censored_status: 0}
    assert all("gross_error_count" in row for row in challenge2["conditions"])
    assert not any("gross_error_count" in row for row in challenge2["pairs"])
    dictionary = public.render_data_dictionary()
    _dictionary_definition_row(
        dictionary, "l10_px", "status table",
    )
    assert "left_censored_below_measured_period_range" in dictionary
    assert "Lower bound beyond the range" in dictionary and "Upper bound below the range" in dictionary
    _dictionary_definition_row(dictionary, "gross_error_count", "condition's deformed pair")
    assert "(`reference_policy`)" in dictionary

    key_names = ("original_campaign_is_not_modified",)
    for document in (report, dictionary):
        for key in key_names:
            document = document.replace(key, "")
        assert "campaign" not in document.casefold()
        assert "private" not in document.casefold()


def test_public_number_format_uses_plain_decimals_for_small_values():
    assert public._format_public_number(8.36e-5) == "0.0000836"
    assert public._format_public_number(2.05e-5) == "0.0000205"
    assert public._format_public_number(0.0) == "0"


def test_public_number_format_leaves_large_values_in_general_format():
    # Only magnitudes below 1 are rewritten without e-notation, as the docstring says.
    assert public._format_public_number(1000.0) == "1e+03"
    assert public._format_public_number(12345.0) == "1.23e+04"
    assert public._format_public_number(999.0) == "999"


def test_public_number_format_keeps_three_significant_digits_for_measured_values():
    # Display trailing zeros consistently for three significant digits
    # in tables and ranges (71.0, not 71).
    assert public._format_public_number(70.99) == "71.0"
    assert public._format_public_number(0.00068) == "0.000680"
    assert public._format_public_number(3.4e-5) == "0.0000340"
    assert public._format_public_number(227.3) == "227"
    assert public._format_public_number(-0.112) == "-0.112"
    # Exact design values, such as a known angle or a fixed threshold, stay short.
    assert public._format_public_number(10.0, keep_trailing_zeros=False) == "10"
    assert public._format_public_number(0.1, keep_trailing_zeros=False) == "0.1"
    assert public._format_public_number(1e-5, keep_trailing_zeros=False) == "0.00001"
    text = _bundled_report()
    assert "0.000439–0.000682" in text
    assert "0.00224–0.00670 px" in text
    assert "| Rotation, Sample 8 (10° known) | Common setting |" in text
    assert "differed from the commanded stage displacement by more than 0.1 px;" in text


def test_report_and_dictionary_do_not_depend_on_the_run_identity_hashes():
    payloads = _new_shape_payloads()
    other = copy.deepcopy(payloads)
    other["provenance.json"]["original_final_summary_sha256"] = "3" * 64
    other["provenance.json"]["original_final_seal_sha256"] = "4" * 64
    assert _render_new_shape(payloads) == _render_new_shape(other)
    assert public.render_data_dictionary(
        provenance=payloads["provenance.json"], settings=payloads["settings.json"],
    ) == public.render_data_dictionary(
        provenance=other["provenance.json"], settings=other["settings.json"],
    )


def test_new_record_states_its_own_correction_strain_and_selection_facts():
    payloads = _new_shape_payloads()
    settings = payloads["settings.json"]
    assert settings["correction_enabled"] is False
    assert settings["optional_correction_arrays_are_not_the_published_scoring_view"] is True
    report = _render_new_shape(payloads)
    assert UNCORRECTED_SCORES in report
    assert (
        "Challenge 1 strain is small strain. "
        "Challenge 2 strain is Green–Lagrange strain."
    ) in report
    assert STRAIN_WINDOW_SENTENCE in report
    assert "engineering strain" not in report
    assert SHAPE_CHOSEN_AFTER_RESULTS in report
    assert RECORDED_SELECTION_NOTE not in report
    assert "retained from" not in report and "has not been recalculated" not in report
    assert "supplement" not in report and "reconstruct" not in report


def _correction_evidence(data, change):
    for score in data["c1"].values():
        for row in score["settings_by_set"].values():
            row["nmt_enabled"] = False
    data["c2"]["top_level_metrics_profile"] = public.UNCORRECTED_SCORING_PROFILE
    for row in data["c2"]["job_metrics"] + data["c2"]["pair_metrics"]:
        row["scoring_profile"] = public.UNCORRECTED_SCORING_PROFILE
    for job in data["c2_plan"]["jobs"]:
        job["settings"]["nmt_enabled"] = True
    if change == "no_c2_correction_arrays":
        for job in data["c2_plan"]["jobs"]:
            job["settings"]["nmt_enabled"] = False
    elif change == "c1_row_unrecorded":
        del data["c1"][campaign.STAGE_C1_DENSITY]["settings_by_set"]["sample16"]["nmt_enabled"]
    elif change == "c1_row_corrected":
        data["c1"][campaign.STAGE_C1_COMMON]["settings_by_set"]["sample2"]["nmt_enabled"] = True
    elif change == "corrected_pair_score":
        data["c2"]["pair_metrics"][7]["scoring_profile"] = "user_enabled_nmt_correction"
    elif change == "profile_unrecorded_on_a_condition":
        del data["c2"]["job_metrics"][3]["scoring_profile"]
    elif change == "summary_profile_unrecorded":
        del data["c2"]["top_level_metrics_profile"]
    elif change == "c2_row_unrecorded_others_off":
        for job in data["c2_plan"]["jobs"]:
            job["settings"]["nmt_enabled"] = False
        del data["c2_plan"]["jobs"][0]["settings"]["nmt_enabled"]


UNCORRECTED_SCORES = (
    "Published scores use uncorrected displacement and strain; optional outlier-corrected values "
    "were not used."
)
CORRECTION_UNKNOWN = "Published scores: whether correction was applied is not available."


@pytest.mark.parametrize(("change", "expected", "scoring_view"), [
    (None, (False, True), UNCORRECTED_SCORES),
    ("no_c2_correction_arrays", (False, True), UNCORRECTED_SCORES),
    ("c2_row_unrecorded_others_off", (False, True), UNCORRECTED_SCORES),
    ("c1_row_unrecorded", (None, None), CORRECTION_UNKNOWN),
    ("c1_row_corrected", (None, None), CORRECTION_UNKNOWN),
    ("corrected_pair_score", (None, None), CORRECTION_UNKNOWN),
    ("profile_unrecorded_on_a_condition", (None, None), CORRECTION_UNKNOWN),
    ("summary_profile_unrecorded", (None, None), CORRECTION_UNKNOWN),
])
def test_correction_state_is_read_from_the_run_record(evidence, change, expected, scoring_view):
    root, data = evidence
    _correction_evidence(data, change)
    payloads = public.build_public_payloads(data, root)
    settings = payloads["settings.json"]
    assert (
        settings["correction_enabled"],
        settings["optional_correction_arrays_are_not_the_published_scoring_view"],
    ) == expected
    report = public.render_readme(
        payloads["summary.json"], provenance=payloads["provenance.json"], settings=settings,
    )
    assert scoring_view in report


def test_report_states_recorded_strain_definitions_per_challenge_without_backfilling():
    payloads = _new_shape_payloads()
    settings = payloads["settings.json"]
    density = settings["challenge1"][campaign.STAGE_C1_DENSITY]
    density["sample14"]["strain_measure"] = "green_lagrange"
    mixed = _render_new_shape(payloads)
    assert "Challenge 1 strain is small strain for Samples 1, 2, 3, " in mixed
    assert (
        ", 16, and 17 and Sample 14 (common setting) and Green–Lagrange strain for "
        "Sample 14 (dense grid). Challenge 2 strain is Green–Lagrange strain."
    ) in mixed
    assert ", 13, 14, 15," not in mixed

    density["sample14"]["strain_measure"] = "engineering"
    settings["challenge1"][public.PUBLIC_C1_COMMON]["sample3"].pop("strain_measure")
    partial = _render_new_shape(payloads)
    assert "Challenge 1 strain is small strain for Samples 1, 2, 3b, 4, " in partial
    assert "; the strain definition is not recorded for Sample 3. Challenge 2 strain is" in partial

    for row in _c1_rows(settings):
        row["strain_measure"] = "unrecognized"
    undefined = _render_new_shape(payloads)
    assert "This run does not record the Challenge 1 strain definition." in undefined
    assert "unrecognized" not in undefined

    for row in _c1_rows(settings):
        row.pop("strain_measure", None)
    for row in list(settings["challenge2_settings_by_condition"].values())[:6]:
        row["strain_measure"] = "true"
    unchanged = copy.deepcopy(settings)
    missing = _render_new_shape(payloads)
    assert settings == unchanged, "Rendering must not fill in settings that the run did not record"
    assert "This run does not record the Challenge 1 strain definition." in missing
    assert (
        "Challenge 2 strain is Green–Lagrange strain for Stars 2, 3, 4, 5, and 6 and true "
        "(logarithmic) strain for Star 1."
    ) in missing
    assert "Challenge 1 strain is" not in missing

    no_settings = public.render_readme(payloads["summary.json"])
    assert "Strain is dimensionless; see settings.json for recorded strain definitions." in no_settings


def test_design_states_options_left_off_and_standard_mode_only_as_recorded():
    payloads = _new_shape_payloads()
    settings = payloads["settings.json"]
    common = settings["challenge1"][public.PUBLIC_C1_COMMON]
    report = _render_new_shape(payloads)
    assert OPTIONS_OFF in report
    assert STANDARD_MODE_NOTE in report
    assert report.index(OPTIONS_OFF) < report.index("## How to read the results")
    assert report.index("## Limits and re-evaluation") < report.index(STANDARD_MODE_NOTE)
    assert "adaptive" not in report.casefold()
    assert SEQUENTIAL_UPDATE_NOTE in report
    assert " ".join((OPTIONS_OFF, CARRYOVER_SEQUENTIAL_NOTE, C2_OPTIONS_OFF, C2_CARRYOVER_NOTE)) in report
    assert STANDARD_MODE_NOTE + " " + DEFAULT_SHAPE_NOTE in report

    # A sequential-reference series does not change the fixed-reference statement.
    assert common["sample8"]["reference_policy"] == "sequential"
    common["sample8"]["fixed_reference_carryover"] = True
    sequential_on = _render_new_shape(payloads)
    assert (
        "In Challenge 1, **Global motion prediction** and **Use progressive analysis** were off for "
        "every condition. In Challenge 1, **Incremental initial guess** was on for Sample 8 (common "
        "setting) and off for the other conditions. " + CARRYOVER_SEQUENTIAL_NOTE
    ) in sequential_on
    assert STANDARD_MODE_NOTE in sequential_on

    assert common["sample1"]["reference_policy"] == "fixed"
    common["sample1"]["fixed_reference_carryover"] = True
    assert STANDARD_MODE_NOTE not in _render_new_shape(payloads)

    for row in _c1_rows(settings):
        row["fixed_reference_carryover"] = False
    del settings["challenge1"][campaign.STAGE_C1_CONDITION]["sample9"]["global_motion_comp"]
    unrecorded = _render_new_shape(payloads)
    assert (
        "In Challenge 1, **Incremental initial guess** and **Use progressive analysis** were off for "
        "every condition. In Challenge 1, the settings do not record **Global motion prediction** "
        "for Sample 9 (condition-specific setting); it was off for the other conditions."
    ) in unrecorded
    # Sample 9 uses a fixed reference in the condition-specific design, so an
    # unrecorded global motion prediction leaves its independence unstated.
    assert settings["challenge1"][campaign.STAGE_C1_CONDITION]["sample9"]["reference_policy"] == "fixed"
    assert STANDARD_MODE_NOTE not in unrecorded

    # A recorded "on" stays stated when other rows lack the key.
    common["sample1"]["fixed_reference_carryover"] = True
    common["sample2"].pop("fixed_reference_carryover")
    partly_recorded = _render_new_shape(payloads)
    assert (
        "In Challenge 1, **Incremental initial guess** was on for Sample 1; the settings do not "
        "record it for Sample 2; it was off for the other conditions."
    ) in partly_recorded
    for row in _c1_rows(settings):
        row["fixed_reference_carryover"] = False
    settings["challenge1"][campaign.STAGE_C1_CONDITION]["sample9"]["global_motion_comp"] = False

    # Fixed-reference independence also needs global motion prediction and the
    # retired adaptive reference recorded as off, and template matching.
    assert STANDARD_MODE_NOTE in _render_new_shape(payloads)
    for key, value in (
        ("global_motion_comp", True), ("adaptive_reference", True), ("method", "OtherMethod"),
    ):
        original = common["sample1"][key]
        common["sample1"][key] = value
        assert STANDARD_MODE_NOTE not in _render_new_shape(payloads), key
        common["sample1"][key] = original
    common["sample1"].pop("adaptive_reference")
    assert STANDARD_MODE_NOTE not in _render_new_shape(payloads)
    common["sample1"]["adaptive_reference"] = False

    for row in _c1_rows(settings):
        for key in ("fixed_reference_carryover", "global_motion_comp", "progressive_subset"):
            row.pop(key, None)
    none_recorded = _render_new_shape(payloads)
    assert (
        "The Challenge 1 settings do not record whether **Incremental initial guess**, **Global "
        "motion prediction**, or **Use progressive analysis** was used. " + CARRYOVER_SEQUENTIAL_NOTE
    ) in none_recorded
    assert "In Challenge 1, **" not in none_recorded
    # The Challenge 2 sentence is read from the Challenge 2 rows only.
    assert C2_OPTIONS_OFF in none_recorded
    assert STANDARD_MODE_NOTE not in none_recorded


@pytest.mark.parametrize("flag", [True, False, "absent"])
def test_sample14_reference_value_paragraph_follows_the_scope_flag(flag):
    payloads = _new_shape_payloads()
    scope = payloads["summary.json"]["scope"]
    if flag == "absent":
        scope.pop("sample14_spatial_resolution_not_validated")
    else:
        scope["sample14_spatial_resolution_not_validated"] = flag
    report = _render_new_shape(payloads)
    withheld = "values published in Table 6 of reference [1] differ from"
    if flag is True:
        assert "Sample 14 spatial resolution is withheld." in report and withheld in report
    else:
        assert withheld not in report
        assert "No Sample 14 spatial-resolution value is inferred from the supplied record." in report


def test_challenge2_endpoint_sentence_does_not_anticipate_the_result():
    report = _render_new_shape()
    assert (
        "The rows below give the smallest and largest tested subset for two fields; all six "
        "subset rows per group are in summary.json."
    ) in report
    assert "tradeoff" not in report


def test_dictionary_describes_recorded_setting_keys_without_run_specific_notes():
    dictionary = public.render_data_dictionary()
    payloads = _new_shape_payloads()
    actual_keys = set().union(*(_recursive_json_keys(value) for value in payloads.values()))
    for key in (
        "fixed_reference_carryover", "global_motion_comp", "progressive_subset", "strain_measure",
        "nmt_enabled", "adaptive_reference", "full_execution_record_included",
    ):
        assert key in actual_keys
        assert f"`{key}`" in dictionary
    assert "Incremental initial guess" in dictionary
    assert "`null` means that the run record does not establish it." in dictionary
    assert re.search(r"\d+\.\d+\.\d+", dictionary) is None
    assert "bundled files record" not in dictionary
    assert "reconstruct" not in dictionary.casefold()
    assert (
        "`correction_enabled = false` together with "
        "`optional_correction_arrays_are_not_the_published_scoring_view = true` records that every "
        "published score was calculated from uncorrected values, whether or not a condition also "
        "computed optional corrected values; `null` means that the run record does not establish it."
    ) in dictionary
    assert "a false `optional_correction_arrays_are_not_the_published_scoring_view`" not in dictionary


def test_dictionary_names_the_challenge2_strain_definition_only_as_recorded():
    payloads = _new_shape_payloads()
    settings = payloads["settings.json"]
    recorded = public.render_data_dictionary(settings=settings)
    assert "when the run recorded it. Challenge 2 uses Green–Lagrange strain." in recorded
    assert "Stars 3, 4, and 6 measure\nGreen–Lagrange strain." in recorded
    assert "records each condition's strain definition" not in recorded
    first = next(iter(settings["challenge2_settings_by_condition"].values()))
    for change in ("engineering", None):
        if change is None:
            first.pop("strain_measure")
        else:
            first["strain_measure"] = change
        other = public.render_data_dictionary(settings=settings)
        assert "Challenge 2 uses Green–Lagrange strain." not in other
        assert "The result report states the recorded Challenge 2 strain definition." in other
        assert "Stars 3, 4, and 6 measure\nstrain." in other
    assert "Challenge 2 uses Green–Lagrange strain." not in public.render_data_dictionary()


@pytest.mark.parametrize("recorded", [None, "green_lagrange"])
def test_sample1_project_uses_the_recorded_strain_measure(evidence, recorded):
    from src.core.io_handler import ProjectFile

    root, data = evidence
    if recorded is not None:
        data["c1"][campaign.STAGE_C1_COMMON]["settings_by_set"]["sample1"]["strain_measure"] = recorded
    output = root.parent / ("strain-measure-" + str(recorded))
    output.mkdir()
    public.write_sample1_project(data, output)
    project = ProjectFile.load(str(output / "sample1.dicproj"))
    expected = recorded or "engineering"
    assert project.preset["strain_measure"] == expected
    assert project.preset["analysis_strain_measure"] == expected


def test_data_dictionary_links_only_to_available_public_result_documents():
    payloads = _bundled_payloads()
    dictionary = public.render_data_dictionary(
        provenance=payloads["provenance.json"], settings=payloads["settings.json"],
    )
    folder = SUITE / "public_results"
    for target in re.findall(r"\[[^]\n]+\]\(([^)]+)\)", dictionary):
        if "://" in target or target.startswith("#"):
            continue
        path, _, fragment = target.partition("#")
        linked = folder / path
        assert linked.is_file(), target
        if fragment:
            content = linked.read_text(encoding="utf-8")
            anchors = {
                re.sub(r"[^a-z0-9 -]", "", heading.casefold()).replace(" ", "-")
                for heading in re.findall(r"^#{1,6} (.+)$", content, re.M)
            }
            assert fragment in anchors, target
    assert "PARTICIPANT_MEI_PROTOCOL.md" not in dictionary
    assert "README.md#how-to-read-the-results" in dictionary


FIXED_BEFORE_RESULTS = (
    "The recorded plan says the settings were fixed before the results were viewed; "
    "that timing cannot be independently verified from this package."
)
SHAPE_CHOSEN_AFTER_RESULTS = (
    "The recorded plan says the Challenge 2 IC-GN shape function was chosen after "
    "earlier results had been viewed; settings.json keeps the full recorded note "
    "(`parameters_selected_after_observing_results_detail`), and the [re-evaluation "
    "guide](../README.md#challenge-2-shape-function) describes the comparison."
)
# A recorded note that cites an unpublished document; the document name is made up.
NOTE_CITING_A_DOCUMENT = (
    "challenge2_icgn_shape only: changed from affine to quadratic on 2026-11-12 "
    "after development runs on the Star 5 and Star 6 images (INTERNAL_NOTES.md "
    "section 2); the other fixed parameters are unchanged from the earlier protocol"
)


def _current_fixed_parameters(run_root, monkeypatch):
    """The fixed parameters that the current protocol writes to a start record."""

    monkeypatch.setattr(campaign, "git_record", lambda: {"head": "a" * 40})
    monkeypatch.setattr(campaign, "environment_record", lambda: {})
    monkeypatch.setattr(campaign, "file_records", lambda _paths: [])
    monkeypatch.setattr(campaign, "require_output_path_budget_report", lambda report: report)
    monkeypatch.setattr(campaign, "write_json_new", lambda _path, _value: None)
    start = campaign.create_start_manifest(
        run_root, mode="development", asset_root=run_root,
        participant_root=run_root, n_workers=0, path_budget={},
    )
    return start["fixed_parameters"]


def _render_new_shape_with(settings):
    payloads = _new_shape_payloads()
    return public.render_readme(
        payloads["summary.json"], provenance=payloads["provenance.json"],
        presentation_version=campaign.product_version(), settings=settings,
    )


def test_current_start_record_carries_selection_after_results_to_public_files(
    evidence, tmp_path, monkeypatch,
):
    root, data = evidence
    fixed = _current_fixed_parameters(tmp_path / "start-record", monkeypatch)
    assert fixed["selection_after_viewing_results"] is True
    note = fixed["selection_after_viewing_results_detail"]
    data["start"]["fixed_parameters"] = fixed
    payloads = public.build_public_payloads(data, root)
    settings = payloads["settings.json"]
    assert settings["parameters_selected_after_observing_results"] is True
    assert settings["parameters_selected_after_observing_results_detail"] == note
    public._audit_public_strings(settings)
    report = public.render_readme(
        payloads["summary.json"], provenance=payloads["provenance.json"], settings=settings,
    )
    assert SHAPE_CHOSEN_AFTER_RESULTS in report
    assert FIXED_BEFORE_RESULTS not in report
    # The note stays in settings.json; the report does not quote it.
    assert note not in report


@pytest.mark.parametrize("recorded", ["no_fixed_parameters", "no_flag", False, "false_with_note"])
def test_unrecorded_or_false_selection_timing_keeps_earlier_settings_output(evidence, recorded):
    root, data = evidence
    if recorded == "no_flag":
        data["start"]["fixed_parameters"] = {"challenge2_icgn_shape": "quadratic"}
    elif recorded is False:
        data["start"]["fixed_parameters"] = {"selection_after_viewing_results": False}
    elif recorded == "false_with_note":
        data["start"]["fixed_parameters"] = {
            "selection_after_viewing_results": False,
            "selection_after_viewing_results_detail": "declared before any analysis",
        }
    settings = public.build_public_payloads(data, root)["settings.json"]
    if recorded in ("no_fixed_parameters", "no_flag"):
        assert settings["parameters_selected_after_observing_results"] is None
    else:
        assert settings["parameters_selected_after_observing_results"] is False
    if recorded == "false_with_note":
        assert settings["parameters_selected_after_observing_results_detail"] == (
            "declared before any analysis"
        )
    else:
        assert "parameters_selected_after_observing_results_detail" not in settings


@pytest.mark.parametrize("fixed", [
    {"selection_after_viewing_results": "true"},
    {"selection_after_viewing_results": 1},
    {"selection_after_viewing_results": True, "selection_after_viewing_results_detail": ""},
    {"selection_after_viewing_results": True, "selection_after_viewing_results_detail": 5},
    {"selection_after_viewing_results": True,
     "selection_after_viewing_results_detail": "first line\nsecond line"},
    {"selection_after_viewing_results": True,
     "selection_after_viewing_results_detail": "see C:/synthetic-private/notes.txt"},
    {"selection_after_viewing_results": True,
     "selection_after_viewing_results_detail": "x" * (public.SELECTION_NOTE_MAX_CHARS + 1)},
])
def test_malformed_selection_timing_is_not_published(evidence, fixed):
    root, data = evidence
    data["start"]["fixed_parameters"] = fixed
    with pytest.raises(public.PublicExportError, match="recorded selection"):
        public.build_public_payloads(data, root)


def test_report_states_selection_timing_only_as_recorded():
    settings = _new_shape_payloads()["settings.json"]
    settings["parameters_selected_after_observing_results"] = False
    settings.pop("parameters_selected_after_observing_results_detail")
    bundled = _render_new_shape_with(settings)
    assert FIXED_BEFORE_RESULTS in bundled
    assert "chosen after earlier results" not in bundled
    # null and absent add no timing sentence; the rest of the report is unchanged.
    without_timing = bundled.replace(FIXED_BEFORE_RESULTS + "\n", "", 1)
    for value in ("null", "absent"):
        changed = copy.deepcopy(settings)
        if value == "null":
            changed["parameters_selected_after_observing_results"] = None
        else:
            changed.pop("parameters_selected_after_observing_results")
        assert _render_new_shape_with(changed) == without_timing
    selected = copy.deepcopy(settings)
    selected["parameters_selected_after_observing_results"] = True
    selected["parameters_selected_after_observing_results_detail"] = NOTE_CITING_A_DOCUMENT
    report = _render_new_shape_with(selected)
    assert report == bundled.replace(FIXED_BEFORE_RESULTS, SHAPE_CHOSEN_AFTER_RESULTS, 1)
    assert "INTERNAL_NOTES" not in report and "section 2" not in report
    # A note that names no recognized parameter is not paraphrased or quoted.
    selected["parameters_selected_after_observing_results_detail"] = (
        "search radius widened after a pilot run (work/notes/pilot.md)"
    )
    report = _render_new_shape_with(selected)
    assert (
        "The recorded plan says at least one setting was chosen after earlier results had "
        "been viewed; settings.json keeps the full recorded note "
        "(`parameters_selected_after_observing_results_detail`)."
    ) in report
    assert "pilot" not in report and "work/" not in report
    selected.pop("parameters_selected_after_observing_results_detail")
    assert (
        "The recorded plan says at least one setting was chosen after earlier results had "
        "been viewed, without naming it."
    ) in _render_new_shape_with(selected)


def test_dictionary_defines_true_false_and_null_selection_timing():
    dictionary = public.render_data_dictionary()
    assert "A false value of\n`parameters_selected_after_observing_results` records" in dictionary
    assert (
        "A true value records that at least one setting was chosen after earlier results "
        "had been viewed; `parameters_selected_after_observing_results_detail`, when "
        "present, gives the run's recorded note on what was chosen."
    ) in dictionary
    assert (
        "`null` means that this package does not state when the settings were chosen."
    ) in dictionary


def _with_shapes(settings, c1_shape=None, c2_shapes=()):
    changed = copy.deepcopy(settings)
    if c1_shape is not None:
        for design in changed["challenge1"].values():
            for row in design.values():
                row["icgn_shape"] = c1_shape
    rows = list(changed["challenge2_settings_by_condition"].values())
    for index, row in enumerate(rows):
        if c2_shapes:
            row["icgn_shape"] = c2_shapes[index % len(c2_shapes)]
    return changed


STRAIN_WINDOW_SENTENCE = (
    "The recorded strain settings use output-grid gradients over a 5 × 5 grid-point window "
    "in every design."
)


def _matching_paragraph(report):
    """The matching paragraph up to its shape-function sentence."""

    line = next(line for line in report.splitlines() if line.startswith("Every design used"))
    assert line.endswith(" " + STRAIN_WINDOW_SENTENCE)
    return line.removesuffix(" " + STRAIN_WINDOW_SENTENCE)


def test_report_states_the_shape_function_of_each_challenge():
    settings = _new_shape_payloads()["settings.json"]
    for row in _c1_rows(settings) + list(settings["challenge2_settings_by_condition"].values()):
        row.pop("icgn_shape")
    # The selection-timing sentence also names the shape function; leave it out here.
    settings["parameters_selected_after_observing_results"] = False
    settings.pop("parameters_selected_after_observing_results_detail")
    bundled = _render_new_shape_with(settings)
    assert "shape function" not in bundled

    both = _render_new_shape_with(_with_shapes(settings, "affine", ("quadratic",)))
    paragraph = _matching_paragraph(both)
    assert paragraph.startswith(
        "Every design used template matching with inverse-compositional Gauss–Newton "
        "(IC-GN) subpixel refinement and fifth-order B-spline interpolation."
    )
    assert paragraph.endswith(
        " The IC-GN shape function was first-order (affine) in every Challenge 1 design "
        "and second-order (quadratic) in Challenge 2."
    )
    assert both.count("shape function") == 1
    assert DEFAULT_SHAPE_NOTE in both and DEFAULT_SHAPE_NOTE not in bundled
    assert both.replace(" " + DEFAULT_SHAPE_NOTE, "", 1) == bundled.replace(
        paragraph.removesuffix(
            " The IC-GN shape function was first-order (affine) in every Challenge 1 design "
            "and second-order (quadratic) in Challenge 2."
        ),
        paragraph, 1,
    )

    challenge2_only = _render_new_shape_with(_with_shapes(settings, None, ("quadratic",)))
    assert _matching_paragraph(challenge2_only).endswith(
        " The IC-GN shape function was second-order (quadratic) in Challenge 2; "
        "the Challenge 1 settings do not record it."
    )
    assert "first-order" not in challenge2_only
    assert DEFAULT_SHAPE_NOTE in challenge2_only

    same = _render_new_shape_with(_with_shapes(settings, "affine", ("affine",)))
    assert DEFAULT_SHAPE_NOTE not in same
    assert _matching_paragraph(same).endswith(
        " The IC-GN shape function was first-order (affine) in every design."
    )

    mixed = _render_new_shape_with(_with_shapes(settings, "affine", ("affine", "quadratic")))
    assert DEFAULT_SHAPE_NOTE not in mixed
    assert _matching_paragraph(mixed).endswith(
        " The IC-GN shape function was first-order (affine) in every Challenge 1 design "
        "and first-order (affine) or second-order (quadratic) in Challenge 2, depending "
        "on the condition."
    )


def test_projected_settings_keep_the_shape_function_of_each_challenge(evidence):
    root, data = evidence
    for score in data["c1"].values():
        for row in score["settings_by_set"].values():
            row["icgn_shape"] = "affine"
    for job in data["c2_plan"]["jobs"]:
        job["settings"]["icgn_shape"] = "quadratic"
    payloads = public.build_public_payloads(data, root)
    settings = payloads["settings.json"]
    assert {
        row["icgn_shape"] for design in settings["challenge1"].values() for row in design.values()
    } == {"affine"}
    assert {
        row["icgn_shape"] for row in settings["challenge2_settings_by_condition"].values()
    } == {"quadratic"}
    report = public.render_readme(
        payloads["summary.json"], provenance=payloads["provenance.json"], settings=settings,
    )
    assert (
        "The IC-GN shape function was first-order (affine) in every Challenge 1 design "
        "and second-order (quadratic) in Challenge 2."
    ) in report


# Design revision 2 of the report text: sentences built from the record.


def _condition_line(report):
    return next(
        line for line in report.splitlines()
        if line.startswith("- **Challenge 1 condition-specific setting:**")
    )


def test_condition_specific_setting_states_the_recorded_differences_from_the_common_setting():
    payloads = _new_shape_payloads()
    settings = payloads["settings.json"]
    condition = settings["challenge1"][campaign.STAGE_C1_CONDITION]
    report = _render_new_shape(payloads)
    assert CONDITION_SPECIFIC_LINE in report
    assert "condition-specific setting for 9 of those series, and a dense-grid" in report
    assert "difficult" not in report

    # Worker count, GPU use, and the reference flag that follows the policy are not compared.
    condition["sample10"].update(n_workers=4, use_gpu=True, update_reference=True)
    assert _condition_line(_render_new_shape(payloads)) == CONDITION_SPECIFIC_LINE

    # Series with different changes form separate groups, ordered by their first series.
    changed = copy.deepcopy(payloads)
    rows = changed["settings.json"]["challenge1"][campaign.STAGE_C1_CONDITION]
    rows["sample10"]["reference_policy"] = "sequential"
    rows["sample12"]["reference_policy"] = "sequential"
    rows["sample9"]["icgn_shape"] = "quadratic"
    assert _condition_line(_render_new_shape(changed)) == (
        "- **Challenge 1 condition-specific setting:** the recorded protocol changes the common "
        "setting per series: output spacing 5 px for Samples 3b and 11b; fixed reference and "
        "search radius 70 px for Sample 8; fixed reference, search radius 70 px, and second-order "
        "shape function for Sample 9; sequential update and search radius 40 px for Sample 10; "
        "search radius 40 px for Samples 11 and 13; no change for Sample 12; fixed reference for "
        "Sample 17. Other settings equal the common setting."
    )

    # A changed key without a wording, a key recorded on one side only, or a
    # series absent from the common setting leaves the general sentence.
    for change in ("unworded_key", "one_sided_key", "unknown_policy", "no_common_row"):
        changed = copy.deepcopy(payloads)
        rows = changed["settings.json"]["challenge1"][campaign.STAGE_C1_CONDITION]
        if change == "unworded_key":
            rows["sample10"]["preprocess_blur_sigma"] = 1.0
        elif change == "one_sided_key":
            rows["sample10"].pop("strain_window")
        elif change == "unknown_policy":
            rows["sample10"]["reference_policy"] = "adaptive"
        else:
            rows["sample99"] = copy.deepcopy(rows["sample10"])
        report = _render_new_shape(changed)
        assert _condition_line(report) == CONDITION_SPECIFIC_GENERAL, change
        assert "Other settings equal the common setting." not in report, change
        if change == "no_common_row":
            assert "condition-specific setting for 10 series, and a dense-grid" in report

    # Without settings, the series count comes from the result groups.
    assert "condition-specific setting for 9 of those series" in public.render_readme(
        payloads["summary.json"]
    )


def test_common_setting_explains_sequential_update_only_when_a_series_uses_it():
    payloads = _new_shape_payloads()
    report = _render_new_shape(payloads)
    assert (
        "Reference image: fixed, or the preceding image (sequential update) for Samples 8, 9, 12, "
        "13, and 17; the recorded protocol assigns the choice per series. " + SEQUENTIAL_UPDATE_NOTE
    ) in report
    for row in payloads["settings.json"]["challenge1"][public.PUBLIC_C1_COMMON].values():
        row["reference_policy"] = "fixed"
    fixed_only = _render_new_shape(payloads)
    assert "Reference image: fixed for every series." in fixed_only
    assert "Sequential update" not in fixed_only and "Incremental correlation" not in fixed_only


def test_challenge2_line_names_star_quantities_only_as_recorded():
    payloads = _new_shape_payloads()
    stars = payloads["summary.json"]["challenge2"]["stars"]
    target = (
        "Each star was analyzed at all six sizes. Stars 1, 2, and 5 are displacement fields and "
        "Stars 3, 4, and 6 are strain fields; Stars 1 and 3 are noise-free."
    )
    assert target in _render_new_shape(payloads)
    for row in stars:
        row["official_summary_unavailable_reason"] = None
    no_noise_free = _render_new_shape(payloads)
    assert (
        "Stars 1, 2, and 5 are displacement fields and Stars 3, 4, and 6 are strain fields."
    ) in no_noise_free
    assert "noise-free" not in no_noise_free.split("## Design", 1)[1].split("## How", 1)[0]
    stars[0].pop("quantity")
    missing = _render_new_shape(payloads)
    assert "Each star was analyzed at all six sizes.\n" in missing
    assert "displacement fields" not in missing


def test_challenge2_options_are_read_from_the_challenge2_rows():
    payloads = _new_shape_payloads()
    c2_rows = payloads["settings.json"]["challenge2_settings_by_condition"]
    assert C2_OPTIONS_OFF in _render_new_shape(payloads)
    c2_rows["star1_subset009"]["global_motion_comp"] = True
    one_on = _render_new_shape(payloads)
    assert (
        "In Challenge 2, **Use progressive analysis** was off for every condition. "
        "In Challenge 2, "
        "**Global motion prediction** was on for Star 1 (9 px subset) and off for the other conditions. "
        + C2_CARRYOVER_NOTE
    ) in one_on
    # Challenge 1 is unchanged, and Challenge 2 states no on/off state for
    # Incremental initial guess, which its rows do not record.
    assert OPTIONS_OFF in one_on
    assert "In Challenge 2, **Incremental" not in one_on
    for row in c2_rows.values():
        row.pop("global_motion_comp")
        row.pop("progressive_subset")
    unrecorded = _render_new_shape(payloads)
    assert (
        "The Challenge 2 settings do not record whether **Global motion prediction** or "
        "**Use progressive analysis** was used."
    ) in unrecorded
    assert "fixed_reference_carryover" not in unrecorded


def test_standard_mode_paragraph_states_each_comparison_only_as_recorded():
    payloads = _new_shape_payloads()
    settings = payloads["settings.json"]
    common = settings["challenge1"][public.PUBLIC_C1_COMMON]
    c2_rows = list(settings["challenge2_settings_by_condition"].values())
    assert STANDARD_MODE_NOTE + " " + DEFAULT_SHAPE_NOTE + "\n" in _render_new_shape(payloads)
    assert "With template matching" not in _render_new_shape(payloads)

    # Only the shape sentence when the fixed-reference results are not independent.
    common["sample1"]["fixed_reference_carryover"] = True
    shape_only = _render_new_shape(payloads)
    assert STANDARD_MODE_NOTE not in shape_only
    assert "\n\n" + DEFAULT_SHAPE_NOTE + "\n\n" in shape_only

    # No shape sentence unless every Challenge 2 condition records the second-order function.
    c2_rows[0]["icgn_shape"] = "affine"
    neither = _render_new_shape(payloads)
    assert DEFAULT_SHAPE_NOTE not in neither and STANDARD_MODE_NOTE not in neither
    common["sample1"]["fixed_reference_carryover"] = False
    assert STANDARD_MODE_NOTE + "\n" in _render_new_shape(payloads)
    c2_rows[0].pop("icgn_shape")
    assert DEFAULT_SHAPE_NOTE not in _render_new_shape(payloads)


def test_application_default_shape_function_is_first_order():
    # The report says the application's default Shape function: setting is First order.
    from src.core.dic_engine import ICGN_SHAPE_AFFINE, DICParameters

    assert DICParameters().icgn_shape == ICGN_SHAPE_AFFINE == "affine"
    assert "`affine` is first order" in public.render_data_dictionary()


def test_coverage_and_l10_items_state_validity_and_scored_fields_only_as_recorded():
    payloads = _new_shape_payloads()
    settings, summary = payloads["settings.json"], payloads["summary.json"]
    recorded_validity = (
        "A point is valid when the values being scored are finite. With the recorded analysis settings, "
        "a point for which the analysis accepts no match has no value (`icgn_fallback = \"nan\"`); "
        "among its acceptance checks, the final zero-mean normalized cross-correlation (ZNCC) must be "
        "at least 0.5 (`icgn_reject_zncc`). Challenge 2 scoring also requires finite `u` and `v` "
        "and ZNCC of at least 0.5; this threshold is a SHINARI-2D choice. Higher coverage means"
    )
    general_validity = (
        "A point is valid when the values being scored are finite; in this evaluation of Challenge 2 "
        "it must also have finite `u` and `v` and zero-mean normalized cross-correlation (ZNCC) of "
        "at least 0.5, a SHINARI-2D choice. Higher coverage means"
    )
    fields = (
        "using measured values along the central image row (vertical displacement `v` for Stars 1, "
        "2, and 5; vertical normal strain `eyy` for Stars 3, 4, and 6) versus spatial period"
    )
    report = _render_new_shape(payloads)
    assert recorded_validity in report and fields in report
    assert "leave a point without a value" not in report and "is below 0.5" not in report
    assert (
        "Noise-floor spread is the sample standard deviation (denominator N_valid−1) of the same "
        "quantity along the same row of the undeformed image pair."
    ) in report
    for change in ("threshold_differs", "fallback_differs", "threshold_missing"):
        changed = copy.deepcopy(payloads)
        row = next(iter(changed["settings.json"]["challenge2_settings_by_condition"].values()))
        if change == "threshold_differs":
            row["icgn_reject_zncc"] = 0.6
        elif change == "fallback_differs":
            row["icgn_fallback"] = "keep"
        else:
            row.pop("icgn_reject_zncc")
        changed_report = _render_new_shape(changed)
        assert general_validity in changed_report, change
        assert "`icgn_reject_zncc`" not in changed_report, change
    assert general_validity in public.render_readme(summary)

    for change in ("other_field", "missing_field"):
        changed = copy.deepcopy(payloads)
        pair = changed["summary.json"]["challenge2"]["pairs"][0]
        if change == "other_field":
            pair["selected_field"] = "u"
        else:
            pair.pop("selected_field")
        changed_report = _render_new_shape(changed)
        assert "using central-row measured values versus spatial period" in changed_report, change
        assert "`eyy` for Stars" not in changed_report, change
    assert settings == _new_shape_payloads()["settings.json"]


def test_dictionary_names_the_scored_fields_only_when_the_summary_records_them():
    payloads = _new_shape_payloads()
    summary = payloads["summary.json"]
    named = (
        "`u`, `v`, the scored field (`selected_field`: `v` for displacement stars, `eyy` for "
        "strain stars) and\nzero-mean normalized cross-correlation (ZNCC), with ZNCC ≥ 0.5."
    )
    plain = "`u`, `v`, the selected field and\nzero-mean normalized cross-correlation (ZNCC), with ZNCC ≥ 0.5."
    assert named in public.render_data_dictionary(summary=summary)
    assert plain in public.render_data_dictionary()
    summary["challenge2"]["conditions"][0]["selected_field"] = "exx"
    assert plain in public.render_data_dictionary(summary=summary)
    # A field is named by the kind of star only when the record pairs them so.
    for change in ("all_v", "swapped", "quantity_missing", "quantities_disagree"):
        changed = _new_shape_payloads()["summary.json"]
        c2 = changed["challenge2"]
        if change == "all_v":
            for row in [*c2["conditions"], *c2["pairs"]]:
                row["selected_field"] = "v"
        elif change == "swapped":
            for row in [*c2["conditions"], *c2["pairs"]]:
                row["selected_field"] = {"v": "eyy", "eyy": "v"}[row["selected_field"]]
        elif change == "quantity_missing":
            c2["stars"][0].pop("quantity")
        else:
            row = next(row for row in c2["conditions"] if row["quantity"] == "displacement")
            row["quantity"] = "strain"
        assert public._scored_fields_by_star(changed) is not None or change == "swapped", change
        assert plain in public.render_data_dictionary(summary=changed), change
        assert named not in public.render_data_dictionary(summary=changed), change
    dictionary = public.render_data_dictionary()
    _dictionary_definition_row(
        dictionary, "metric_valid",
        "at least 13 in a deformed pair, one per coefficient of the degree-12 fit, and at least 2 "
        "in a noise-floor pair",
    )
    _dictionary_definition_row(
        dictionary, "mei",
        "noise-floor spread × L10 for displacement (px²), squared noise-floor spread × L10 for strain",
    )
    _dictionary_definition_row(
        dictionary, "gross_error_count", "This SHINARI-2D diagnostic is not a pass/fail metric.",
    )
    assert (
        "`valid_inputs` counts groups whose input archive matched the input catalog (size, "
        "SHA-256, file names, and decoded image content)"
    ) in dictionary
    assert (
        "Settings assigned per series in the recorded protocol for selected series; "
        "`challenge1_protocol.json` states their purpose and selection rule under "
        "`official_condition_fit_v1`. |"
    ) in dictionary
    assert "difficult" not in dictionary
    assert (
        "`global_motion_comp` (**Global motion prediction**), and `progressive_subset` "
        "(**Use progressive analysis**)"
    ) in dictionary


def _dense_frames(summary, name):
    return [
        row for row in summary["challenge1"][campaign.STAGE_C1_DENSITY]["frames"]
        if row["set_name"] == name and row["is_reference_image"] is False
    ]


def test_challenge1_table_adds_component_coverage_only_when_recorded():
    payloads = _new_shape_payloads()
    summary = payloads["summary.json"]
    report = _render_new_shape(payloads)
    for case, coverage in (
        ("Strain sign change, Sample 11b", "; valid 2,880 / 2,880 point-comparisons |"),
        ("Known sinusoidal field, Sample 14", "; valid 117,000 / 117,000 point-comparisons |"),
        ("Known gradient field, Sample 15", "; valid 538,432 / 538,432 point-comparisons |"),
    ):
        row = next(line for line in report.splitlines() if line.startswith(f"| {case} |"))
        assert row.endswith(coverage), row
    frames = _dense_frames(summary, "sample14")
    frames[0]["metrics"]["strain_exx"]["valid_point_count"] -= 7
    differing = _render_new_shape(payloads)
    assert (
        "; valid 117,000 / 117,000 (displacement) and 116,993 / 117,000 (strain) point-comparisons |"
    ) in differing
    frames[0]["metrics"]["strain_exx"]["valid_point_count"] = None
    unknown = _render_new_shape(payloads)
    row = next(
        line for line in unknown.splitlines() if line.startswith("| Known sinusoidal field, Sample 14 |")
    )
    assert "point-comparisons" not in row


def test_unavailable_common_scores_say_all_target_images_only_when_recorded():
    payloads = _new_shape_payloads()
    summary = payloads["summary.json"]
    all_form = (
        "135 / 146 target-image comparisons with known truth values were scored; 11 were "
        "unavailable (all 3 target images of Sample 14 and all 8 of Sample 15)."
    )
    assert all_form in _render_new_shape(payloads)
    group = next(
        row for row in summary["challenge1"][public.PUBLIC_C1_COMMON]["groups"]
        if row["set_name"] == "sample15"
    )
    group["planned_comparison_count"] = 9
    partial = _render_new_shape(payloads)
    assert "11 were unavailable (3 for Sample 14 and 8 for Sample 15)." in partial
    assert "all 3 target images" not in partial


def test_unavailable_common_scores_give_a_breakdown_and_cause_only_when_the_counts_agree():
    payloads = _new_shape_payloads()
    report = _render_new_shape(payloads)
    assert "11 were unavailable (all 3 target images of Sample 14 and all 8 of Sample 15). " in report
    assert GRID_CAUSE in report
    group = next(
        row for row in payloads["summary.json"]["challenge1"][public.PUBLIC_C1_COMMON]["groups"]
        if row["set_name"] == "sample15"
    )
    # The group records now count one unavailable comparison fewer than the frame rows show.
    group["successfully_scored_quantitative_condition_count"] += 1
    differing = _render_new_shape(payloads)
    assert "136 / 146 target-image comparisons with known truth values were scored; 10 were unavailable. " in differing
    assert "10 were unavailable (" not in differing
    limits = next(line for line in differing.splitlines() if line.startswith("Under the Challenge 1 common"))
    assert "Sample 14" not in limits and "Sample 15" not in limits
    assert NO_INFERRED_CAUSE in differing
    assert "did not cover the official" not in differing
    assert GENERAL_UNAVAILABLE_CAUSE not in differing


def _limits_line(report):
    return next(line for line in report.splitlines() if line.startswith("Under the Challenge 1 common"))


DENSE_GRID_FOLLOWUP = (
    "The dense-grid design scored those cases separately; its results do not replace the unavailable "
    "common-setting scores."
)


@pytest.mark.parametrize("change", [
    None, "unavailable_outside_dense_grid", "breakdown_not_written", "dense_score_failed",
])
def test_dense_grid_followup_is_written_only_for_a_breakdown_scored_by_the_dense_grid(change):
    payloads = _new_shape_payloads()
    summary = payloads["summary.json"]
    groups = summary["challenge1"][public.PUBLIC_C1_COMMON]["groups"]
    if change == "unavailable_outside_dense_grid":
        _first_target_frame(summary, public.PUBLIC_C1_COMMON, "sample1")["scoring_status"] = "failed"
        next(row for row in groups if row["set_name"] == "sample1")[
            "successfully_scored_quantitative_condition_count"
        ] -= 1
    elif change == "breakdown_not_written":
        next(row for row in groups if row["set_name"] == "sample15")[
            "successfully_scored_quantitative_condition_count"
        ] += 1
    elif change == "dense_score_failed":
        _first_target_frame(summary, campaign.STAGE_C1_DENSITY, "sample14")["scoring_status"] = "failed"
    limits = _limits_line(_render_new_shape(payloads))
    if change is None:
        assert limits.endswith(" " + DENSE_GRID_FOLLOWUP), limits
    else:
        assert "dense-grid design" not in limits, limits
        assert not limits.endswith(" "), limits
    if change == "unavailable_outside_dense_grid":
        assert "12 were unavailable (" in limits
    elif change == "breakdown_not_written":
        assert "10 were unavailable. " in limits


def test_no_unavailable_common_score_ends_the_count_without_a_cause():
    payloads = _new_shape_payloads()
    summary = payloads["summary.json"]
    common = summary["challenge1"][public.PUBLIC_C1_COMMON]
    for row in common["frames"]:
        if row["is_reference_image"] is False and row["quantitatively_scored"] is True:
            row["scoring_status"] = "success"
    for row in common["groups"]:
        row["successfully_scored_quantitative_condition_count"] = row["quantitative_condition_count"]
    assert _limits_line(_render_new_shape(payloads)) == (
        "Under the Challenge 1 common setting, 146 / 146 target-image comparisons with known truth "
        "values were scored; 0 were unavailable."
    )


TRADEOFF_ALL_SIZES = (
    "Across all six tested subset sizes in Star 5 and Star 6 (whose spatial-period range extends to "
    "300 px), each larger subset gave lower noise-floor spread and a longer 90% recovery period. "
    "Consequently, no tested size was both the least noisy and the best at recovering fine spatial "
    "detail. This observation applies only to these two benchmark fields and does not define a "
    "universally optimal subset size."
)
TRADEOFF_EXCEPTION_HEAD = (
    "Across the six tested subset sizes in Star 5 and Star 6 (whose spatial-period range extends to "
    "300 px), larger subsets gave lower noise-floor spread and a longer 90% recovery period, except that "
)
TRADEOFF_EXCEPTION_TAIL = (
    ". In neither field was one tested size both the least noisy and the best at recovering fine "
    "spatial detail. This observation applies only to these two benchmark fields and does not define "
    "a universally optimal subset size."
)
TRADEOFF_NOT_MONOTONIC = (
    "The rows do not show one monotonic trend across all six sizes in both fields, so the comparison "
    "of the smallest and largest subsets should not be generalized."
)

# Star 5 and Star 6 rows of a run with the second-order shape function:
# subset size -> (L10 in px, noise-floor spread). Only Star 5 at 19 px breaks the trend.
SECOND_ORDER_STAR_ROWS = {
    5: {9: (25.538374, 0.046554019), 19: (24.863723, 0.016526601), 29: (35.600941, 0.010306608),
        39: (47.424299, 0.0074462114), 49: (62.001095, 0.0055651075), 59: (71.924953, 0.0046978448)},
    6: {9: (21.504582, 0.012965237), 19: (26.277155, 0.0030775264), 29: (35.766498, 0.0015870403),
        39: (46.779331, 0.00095608791), 49: (58.149993, 0.00064705074), 59: (70.918241, 0.00049041642)},
}


# Star 5 and Star 6 rows of an earlier record computed with the first-order shape function:
# subset size -> (L10 in px, noise-floor spread). Every larger subset lowers the
# noise and lengthens the L10, so the exception cases below start from a record
# without exceptions.
FIRST_ORDER_STAR_ROWS = {
    5: {9: (32.75907028156375, 0.03649112531560153), 19: (71.02726388431495, 0.009583880642692302),
        29: (103.478935402605, 0.005786342893091586), 39: (143.45540411384263, 0.003774594320032902),
        49: (185.67197212695174, 0.003223228509224985), 59: (227.2377020508854, 0.002633885593304178)},
    6: {9: (26.235408670995525, 0.009577766119532228), 19: (66.05641356729137, 0.0015359411601763016),
        29: (96.23866294243678, 0.0007808402096763924), 39: (128.41965747570748, 0.00043238753694837433),
        49: (173.15075916456277, 0.00034742170668934007), 59: (208.18445488128395, 0.0002814486792858288)},
}


def _tradeoff_paragraph(changes=None, rows=None):
    payloads = _new_shape_payloads()
    conditions = payloads["summary.json"]["challenge2"]["conditions"]
    for star, by_size in (rows or {}).items():
        for size, (l10, noise) in by_size.items():
            row = next(r for r in conditions if r["star"] == star and r["subset_size"] == size)
            row["l10_px"], row["noise_sample_std_ddof1"] = l10, noise
            row["spatial_resolution_status"] = "exact_upward_crossing_observed"
    for (star, size, key), value in (changes or {}).items():
        row = next(r for r in conditions if r["star"] == star and r["subset_size"] == size)
        row[key] = value
    report = _render_new_shape(payloads)
    return next(
        line for line in report.splitlines()
        if line.startswith(("Across ", "The rows do not show", "At least one"))
    )


def test_tradeoff_without_exceptions_keeps_the_all_sizes_sentence():
    assert _tradeoff_paragraph(rows=FIRST_ORDER_STAR_ROWS) == TRADEOFF_ALL_SIZES


def test_tradeoff_names_the_one_exception_in_a_second_order_record():
    assert _tradeoff_paragraph(rows=SECOND_ORDER_STAR_ROWS) == (
        TRADEOFF_EXCEPTION_HEAD
        + "in Star 5 the 90% recovery period at 19 px (24.9 px) was not longer than at 9 px (25.5 px)"
        + TRADEOFF_EXCEPTION_TAIL
    )


@pytest.mark.parametrize(("changes", "exceptions"), [
    (
        {(5, 29, "noise_sample_std_ddof1"): 0.0101},
        "in Star 5 the noise-floor spread at 29 px (0.0101 px) was not lower than at 19 px (0.00958 px)",
    ),
    (
        {(6, 29, "noise_sample_std_ddof1"): 0.00159},
        "in Star 6 the noise-floor spread at 29 px (0.00159) was not lower than at 19 px (0.00154)",
    ),
    (
        {(5, 19, "l10_px"): 30.0, (5, 19, "noise_sample_std_ddof1"): 0.0400},
        "in Star 5 the 90% recovery period at 19 px (30.0 px) was not longer than at 9 px (32.8 px) "
        "and that in Star 5 the noise-floor spread at 19 px (0.0400 px) was not lower than at 9 px "
        "(0.0365 px)",
    ),
    (
        {(6, 19, "l10_px"): 26.0, (5, 49, "noise_sample_std_ddof1"): 0.00400},
        "in Star 5 the noise-floor spread at 49 px (0.00400 px) was not lower than at 39 px (0.00377 px) "
        "and that in Star 6 the 90% recovery period at 19 px (26.0 px) was not longer than at 9 px (26.2 px)",
    ),
    (
        {(5, 49, "l10_px"): 140.0, (5, 29, "noise_sample_std_ddof1"): 0.0101},
        "in Star 5 the noise-floor spread at 29 px (0.0101 px) was not lower than at 19 px (0.00958 px) "
        "and that in Star 5 the 90% recovery period at 49 px (140 px) was not longer than at 39 px (143 px)",
    ),
    (
        # Equal values are exceptions: the L10 did not lengthen, or the noise did not fall.
        {(6, 19, "l10_px"): 26.235408670995525},
        "in Star 6 the 90% recovery period at 19 px (26.2 px) was not longer than at 9 px (26.2 px)",
    ),
    (
        {(5, 29, "noise_sample_std_ddof1"): 0.009583880642692302},
        "in Star 5 the noise-floor spread at 29 px (0.00958 px) was not lower than at 19 px (0.00958 px)",
    ),
], ids=["star5-noise", "star6-noise", "two-same-pair", "two-star5-first", "two-pairs-in-one-star",
        "equal-l10", "equal-noise"])
def test_tradeoff_names_one_or_two_exceptions(changes, exceptions):
    assert _tradeoff_paragraph(changes, rows=FIRST_ORDER_STAR_ROWS) == (
        TRADEOFF_EXCEPTION_HEAD + exceptions + TRADEOFF_EXCEPTION_TAIL
    )


@pytest.mark.parametrize("changes", [
    {(5, 19, "l10_px"): 30.0, (5, 29, "noise_sample_std_ddof1"): 0.0101,
     (6, 29, "noise_sample_std_ddof1"): 0.00159},
    # Star 5 at 9 px is both the least noisy size and the size with the shortest L10.
    {(5, 9, "noise_sample_std_ddof1"): 0.001},
], ids=["three-exceptions", "minima-overlap"])
def test_tradeoff_withholds_the_trend_for_three_exceptions_or_shared_minima(changes):
    assert _tradeoff_paragraph(changes, rows=FIRST_ORDER_STAR_ROWS) == TRADEOFF_NOT_MONOTONIC


@pytest.mark.parametrize("changes", [
    # Star 5 at 29 px: the L10 is shorter than at 19 px (the named neighbour
    # exception) and also shorter than at 9 px, which is not a neighbour.
    {(5, 29, "l10_px"): 30.0},
    # Star 5 at 39 px: the noise is higher than at 29 px (the named neighbour
    # exception) and also higher than at 19 px, which is not a neighbour.
    {(5, 39, "noise_sample_std_ddof1"): 0.0100},
    # Equal values between sizes that are not neighbours also break the trend.
    {(5, 29, "l10_px"): 32.75907028156375},
    {(6, 39, "noise_sample_std_ddof1"): 0.0015359411601763016},
], ids=["l10-beyond-neighbour", "noise-beyond-neighbour", "equal-l10-beyond-neighbour",
        "equal-noise-beyond-neighbour"])
def test_tradeoff_withholds_the_trend_when_sizes_that_are_not_neighbours_are_reversed(changes):
    assert _tradeoff_paragraph(changes, rows=FIRST_ORDER_STAR_ROWS) == TRADEOFF_NOT_MONOTONIC


def test_sample16_diagnostic_sentence_names_the_compared_quantity():
    report = _render_new_shape()
    assert (
        "A SHINARI-2D diagnostic counted 477 valid points (0.93% of planned point-comparisons) whose "
        "horizontal displacement differed from the commanded stage displacement by more than "
        "0.1 px; missing points were counted separately."
    ) in report
    assert "local-error threshold" not in report


@pytest.mark.parametrize("c2_nmt", [
    (True, False, False), (False, False, False), (False, None, False), (True, None, False),
])
def test_uncorrected_scores_set_the_optional_array_flag_true_whatever_challenge2_computed(c2_nmt):
    summary = _new_shape_payloads()["summary.json"]
    score = {
        "top_level_metrics_profile": public.UNCORRECTED_SCORING_PROFILE,
        "job_metrics": summary["challenge2"]["conditions"],
        "pair_metrics": summary["challenge2"]["pairs"],
    }
    challenge1 = {"design": {"sample1": {"nmt_enabled": False}}}
    challenge2 = {
        f"job{index}": ({} if value is None else {"nmt_enabled": value})
        for index, value in enumerate(c2_nmt)
    }
    # Established: no published score used corrected values, so the flag named
    # "optional arrays are not the published scoring view" is true.
    assert public._recorded_correction_state(challenge1, score) == (False, True)
    assert public._recorded_correction_state(challenge1, score, challenge2) == (False, True)
    # When Challenge 1 does not record correction as off, neither value is established.
    for c1_row in ({"nmt_enabled": True}, {}):
        assert public._recorded_correction_state(
            {"design": {"sample1": {"nmt_enabled": False}, "sample2": c1_row}}, score,
        ) == (None, None)
    assert public._recorded_correction_state({}, score) == (None, None)
    # A design whose conditions cannot be read does not count as recording correction off.
    for unreadable in (["x"], {}, None):
        assert public._recorded_correction_state(
            {"design": {"sample1": {"nmt_enabled": False}}, "other": unreadable}, score,
        ) == (None, None)
    # Without uncorrected published scores, neither value is established.
    score["top_level_metrics_profile"] = None
    assert public._recorded_correction_state(challenge1, score) == (None, None)
    score["top_level_metrics_profile"] = public.UNCORRECTED_SCORING_PROFILE
    score["job_metrics"] = [dict(score["job_metrics"][0], scoring_profile="user_enabled_nmt_correction")]
    assert public._recorded_correction_state(challenge1, score) == (None, None)


def test_shape_function_selection_links_to_the_given_guide_section():
    payloads = _new_shape_payloads()
    report = public.render_readme(
        payloads["summary.json"], provenance=payloads["provenance.json"],
        settings=payloads["settings.json"], reevaluation_guide="../PUBLIC_REPRODUCTION.md",
    )
    assert (
        "and the [re-evaluation guide](../PUBLIC_REPRODUCTION.md#challenge-2-shape-function) "
        "describes the comparison."
    ) in report
    # The published folder carries this guide as README.md.
    guide_path = SUITE / "PUBLIC_REPRODUCTION.md"
    if not guide_path.is_file():
        guide_path = SUITE / "README.md"
    guide = guide_path.read_text(encoding="utf-8")
    assert "\n## Challenge 2 shape function\n" in guide


DENSE_GRID_COMPARED = (
    "- **Challenge 1 dense-grid setting:** output spacing 5 px for Samples 14–16; other settings "
    "equal the common setting. Samples 14–15 are scored on the official 5 px truth grid."
)
DENSE_GRID_GENERAL = (
    "- **Challenge 1 dense-grid setting:** output spacing 5 px for Samples 14–16; Samples 14–15 "
    "are scored on the official 5 px truth grid."
)


def _dense_line(report):
    return next(
        line for line in report.splitlines()
        if line.startswith("- **Challenge 1 dense-grid setting:**")
    )


def test_dense_grid_line_says_other_settings_equal_only_when_recorded():
    payloads = _new_shape_payloads()
    assert _dense_line(_render_new_shape(payloads)) == DENSE_GRID_COMPARED
    assert _dense_line(_bundled_report()) == DENSE_GRID_COMPARED

    # Worker count, GPU use, and the reference flag are not compared.
    changed = copy.deepcopy(payloads)
    changed["settings.json"]["challenge1"][campaign.STAGE_C1_DENSITY]["sample16"].update(
        n_workers=4, use_gpu=True, update_reference=True,
    )
    assert _dense_line(_render_new_shape(changed)) == DENSE_GRID_COMPARED

    # The spacing is read from the record when every series shares it.
    changed = copy.deepcopy(payloads)
    for row in changed["settings.json"]["challenge1"][campaign.STAGE_C1_DENSITY].values():
        row["step_size"] = 4
    assert _dense_line(_render_new_shape(changed)) == DENSE_GRID_COMPARED.replace(
        "output spacing 5 px", "output spacing 4 px"
    )

    for change in (
        "other_key", "one_sided_key", "spacings_differ", "missing_series", "extra_series",
        "no_common_row",
    ):
        changed = copy.deepcopy(payloads)
        dense = changed["settings.json"]["challenge1"][campaign.STAGE_C1_DENSITY]
        common = changed["settings.json"]["challenge1"][public.PUBLIC_C1_COMMON]
        if change == "other_key":
            dense["sample15"]["subset_size"] = 31
        elif change == "one_sided_key":
            dense["sample15"].pop("strain_window")
        elif change == "spacings_differ":
            dense["sample16"]["step_size"] = 4
        elif change == "missing_series":
            dense.pop("sample16")
        elif change == "extra_series":
            dense["sample13"] = copy.deepcopy(dense["sample16"])
        else:
            common.pop("sample14")
        assert _dense_line(_render_new_shape(changed)) == DENSE_GRID_GENERAL, change
    assert "other settings equal the common setting" not in public.render_readme(payloads["summary.json"])


def test_incremental_initial_guess_sentences_follow_the_record():
    payloads = _new_shape_payloads()
    report = _render_new_shape(payloads)
    assert " ".join((OPTIONS_OFF, CARRYOVER_SEQUENTIAL_NOTE, C2_OPTIONS_OFF, C2_CARRYOVER_NOTE)) in report
    assert report.count(CARRYOVER_NOTE) == 1
    assert OLD_CARRYOVER_NOTE not in report and OLD_C2_CARRYOVER_NOTE not in report

    # Without a sequential series in the common setting, sequential update is not contrasted.
    fixed = copy.deepcopy(payloads)
    for row in fixed["settings.json"]["challenge1"][public.PUBLIC_C1_COMMON].values():
        row["reference_policy"] = "fixed"
    fixed_report = _render_new_shape(fixed)
    assert (
        OPTIONS_OFF + " " + CARRYOVER_NOTE + ". " + C2_OPTIONS_OFF + " " + C2_CARRYOVER_NOTE
    ) in fixed_report
    assert "different option from sequential update" not in fixed_report

    # An unknown reference policy is not described as sequential either.
    unknown = copy.deepcopy(payloads)
    unknown["settings.json"]["challenge1"][public.PUBLIC_C1_COMMON]["sample8"]["reference_policy"] = "adaptive"
    unknown_report = _render_new_shape(unknown)
    assert CARRYOVER_NOTE + ". " in unknown_report
    assert "different option from sequential update" not in unknown_report

    # The Challenge 2 sentence needs recorded image pairs.
    no_pairs = copy.deepcopy(payloads)
    no_pairs["summary.json"]["challenge2"]["pairs"] = []
    no_pairs_report = _render_new_shape(no_pairs)
    assert C2_CARRYOVER_NOTE not in no_pairs_report
    assert CARRYOVER_SEQUENTIAL_NOTE + " " + C2_OPTIONS_OFF + "\n" in no_pairs_report

    # Without settings no option sentence is written, so neither sentence is added.
    bare = public.render_readme(payloads["summary.json"])
    assert CARRYOVER_NOTE not in bare and C2_CARRYOVER_NOTE not in bare


C2_ALL_OPTIONS_OFF = (
    "In Challenge 2, **Incremental initial guess**, **Global motion prediction**, and "
    "**Use progressive analysis** were off for every condition."
)


@pytest.mark.parametrize("recorded", [
    "absent", "all_false", "one_true", "one_row_only", "all_none", "all_string",
])
def test_challenge2_incremental_initial_guess_is_stated_as_recorded(recorded):
    payloads = _new_shape_payloads()
    c2_rows = payloads["settings.json"]["challenge2_settings_by_condition"]
    assert all("fixed_reference_carryover" not in row for row in c2_rows.values())
    if recorded in ("all_false", "one_true"):
        for row in c2_rows.values():
            row["fixed_reference_carryover"] = False
    if recorded == "one_true":
        c2_rows["star1_subset009"]["fixed_reference_carryover"] = True
    if recorded == "one_row_only":
        c2_rows["star1_subset009"]["fixed_reference_carryover"] = False
    if recorded in ("all_none", "all_string"):
        # The key is present without a boolean value: the settings have an
        # entry, so the static sentence does not apply.
        for row in c2_rows.values():
            row["fixed_reference_carryover"] = None if recorded == "all_none" else "on"
    report = _render_new_shape(payloads)
    assert OLD_C2_CARRYOVER_NOTE not in report
    if recorded == "absent":
        # No Challenge 2 row records the option: no on/off state, one static sentence.
        assert C2_OPTIONS_OFF + " " + C2_CARRYOVER_NOTE + "\n" in report
        assert report.count(C2_CARRYOVER_NOTE) == 1
        assert "In Challenge 2, **Incremental" not in report
        return
    # A recorded value puts the option through the general wording, as in Challenge 1.
    assert C2_CARRYOVER_NOTE not in report
    if recorded == "all_false":
        assert C2_ALL_OPTIONS_OFF + "\n" in report
    elif recorded == "one_true":
        assert (
            C2_OPTIONS_OFF + " In Challenge 2, **Incremental initial guess** was on for Star 1 "
            "(9 px subset) and off for the other conditions.\n"
        ) in report
    elif recorded == "one_row_only":
        assert C2_OPTIONS_OFF + " In Challenge 2, the settings do not record **Incremental initial guess** for " in report
    else:
        assert (
            C2_OPTIONS_OFF + " The Challenge 2 settings do not record whether **Incremental initial "
            "guess** was used.\n"
        ) in report
    # Challenge 1 keeps its own sentences.
    assert " ".join((OPTIONS_OFF, CARRYOVER_SEQUENTIAL_NOTE)) in report


def test_challenge2_procedure_leaves_incremental_initial_guess_off():
    # The report's static Challenge 2 sentence relies on the procedure never
    # passing the option, so that the engine default (off) applies.
    import ast

    import challenge2_definition as c2_definition
    import run_challenge2
    from src.core.dic_engine import DICParameters

    assert DICParameters().fixed_reference_carryover is False
    source = (SUITE / "run_challenge2.py").read_text(encoding="utf-8")
    function = next(
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == "_dic_parameters"
    )
    calls = [
        node for node in ast.walk(function)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "DICParameters"
    ]
    assert len(calls) == 1 and not calls[0].args
    keywords = [keyword.arg for keyword in calls[0].keywords]
    assert None not in keywords  # no **mapping that could carry the option
    assert "fixed_reference_carryover" not in keywords
    assert "fixed_reference_carryover" not in source
    for profile in c2_definition.STRAIN_PROFILES:
        for job in c2_definition.planned_jobs(strain_profile=profile):
            settings = job["settings"]
            assert "fixed_reference_carryover" not in settings, job["job_id"]
            # Even a settings entry would not reach the engine.
            params = run_challenge2._dic_parameters(dict(settings, fixed_reference_carryover=True))
            assert params.fixed_reference_carryover is False, job["job_id"]


def test_validity_sentence_replaces_the_single_zncc_rule():
    report = _render_new_shape()
    assert (
        "With the recorded analysis settings, a point for which the analysis accepts no match has no "
        "value (`icgn_fallback = \"nan\"`); among its acceptance checks, the final zero-mean "
        "normalized cross-correlation (ZNCC) must be at least 0.5 (`icgn_reject_zncc`). Challenge 2 "
        "scoring also requires finite `u` and `v` and ZNCC of at least 0.5; this threshold is a "
        "SHINARI-2D choice."
    ) in report
    assert "The recorded analysis settings leave a point without a value" not in report
    assert "both thresholds" not in report


def _sequential_frames(summary, stage, name):
    frames = summary["challenge1"][stage]["frames"]
    return sorted((row for row in frames if row["set_name"] == name), key=lambda row: row["frame_ordinal"])


def _make_density_series_sequential(payloads, name="sample14"):
    """Record one dense-grid series as sequential and return its rows in frame order."""

    density = payloads["settings.json"]["challenge1"][campaign.STAGE_C1_DENSITY]
    assert density[name]["reference_policy"] != "sequential"
    density[name]["reference_policy"] = "sequential"
    rows = _sequential_frames(payloads["summary.json"], campaign.STAGE_C1_DENSITY, name)
    assert len(rows) >= 2
    return rows


FORM_A_CHANGES = {
    "none", "file_order_reversed", "density_sequential_never_increases",
    "adaptive_true_on_fixed_series_only", "adaptive_missing_on_sequential",
    "adaptive_none_on_sequential", "adaptive_string_on_sequential",
}


@pytest.mark.parametrize("change", [
    "none", "count_increases", "count_missing", "count_not_integer",
    "count_true", "count_false", "count_negative",
    "condition_design_increases", "ordinal_missing", "single_rows_only",
    "file_order_reversed", "ordinals_swapped_so_counts_increase",
    "reference_row_lower_than_next",
    "density_sequential_increases", "density_sequential_never_increases",
    "density_sequential_rows_removed", "density_sequential_adaptive_true",
    "common_sequential_rows_removed", "condition_sequential_rows_removed",
    "adaptive_true_on_sequential", "adaptive_true_on_condition_sequential",
    "adaptive_true_on_fixed_series_only",
    "adaptive_missing_on_sequential", "adaptive_none_on_sequential",
    "adaptive_string_on_sequential",
])
def test_sequential_update_note_states_persistence_only_when_counts_never_increase(change):
    payloads = _new_shape_payloads()
    summary = payloads["summary.json"]
    common = public.PUBLIC_C1_COMMON
    rows = _sequential_frames(summary, common, "sample8")
    assert len(rows) >= 3
    counts = [row["finite_subset_point_count"] for row in rows]
    assert all(later <= earlier for earlier, later in zip(counts, counts[1:]))
    if change == "count_increases":
        rows[2]["finite_subset_point_count"] = rows[1]["finite_subset_point_count"] + 1
    elif change == "count_missing":
        rows[2].pop("finite_subset_point_count")
    elif change == "count_not_integer":
        rows[2]["finite_subset_point_count"] = float(rows[2]["finite_subset_point_count"])
    elif change in {"count_true", "count_false", "count_negative"}:
        # On the last row a bool or a negative value would not break the
        # never-increasing order, so only the integer check can reject it.
        assert rows[-2]["finite_subset_point_count"] >= 1
        rows[-1]["finite_subset_point_count"] = {
            "count_true": True, "count_false": False, "count_negative": -1,
        }[change]
    elif change == "condition_design_increases":
        fit = _sequential_frames(summary, campaign.STAGE_C1_CONDITION, "sample13")
        assert payloads["settings.json"]["challenge1"][campaign.STAGE_C1_CONDITION]["sample13"][
            "reference_policy"] == "sequential"
        fit[-1]["finite_subset_point_count"] = fit[-2]["finite_subset_point_count"] + 1
    elif change == "ordinal_missing":
        # Equal counts never increase in any order, so only the missing
        # frame_ordinal itself can select form B.
        for row in rows:
            row["finite_subset_point_count"] = rows[-1]["finite_subset_point_count"]
        rows[2].pop("frame_ordinal")
    elif change == "file_order_reversed":
        # The file order is reversed; ordered by frame_ordinal the counts still
        # never increase.
        frames = summary["challenge1"][common]["frames"]
        positions = [index for index, row in enumerate(frames) if row["set_name"] == "sample8"]
        assert len(positions) == len(rows)
        for index, row in zip(positions, reversed(rows)):
            frames[index] = row
        file_counts = [frames[index]["finite_subset_point_count"] for index in positions]
        assert any(later > earlier for earlier, later in zip(file_counts, file_counts[1:]))
    elif change == "ordinals_swapped_so_counts_increase":
        # The file order keeps never-increasing counts; ordered by frame_ordinal
        # the count rises from the second to the third target image.
        assert not rows[1]["is_reference_image"] and not rows[2]["is_reference_image"]
        assert rows[1]["finite_subset_point_count"] > rows[2]["finite_subset_point_count"]
        frames = summary["challenge1"][common]["frames"]
        assert frames.index(rows[1]) < frames.index(rows[2])
        rows[1]["frame_ordinal"], rows[2]["frame_ordinal"] = (
            rows[2]["frame_ordinal"], rows[1]["frame_ordinal"])
    elif change == "reference_row_lower_than_next":
        assert rows[0]["is_reference_image"] and rows[0]["frame_ordinal"] == 0
        rows[0]["finite_subset_point_count"] = rows[1]["finite_subset_point_count"] - 1
    elif change == "density_sequential_increases":
        dense = _make_density_series_sequential(payloads)
        for row in dense:
            row["finite_subset_point_count"] = 100
        dense[-1]["finite_subset_point_count"] = 101
    elif change == "density_sequential_never_increases":
        dense = _make_density_series_sequential(payloads)
        for row in dense:
            row["finite_subset_point_count"] = 100
    elif change == "density_sequential_rows_removed":
        # The dense-grid series is recorded as sequential, but its design has no rows for it.
        _make_density_series_sequential(payloads)
        design = summary["challenge1"][campaign.STAGE_C1_DENSITY]
        design["frames"] = [row for row in design["frames"] if row["set_name"] != "sample14"]
    elif change == "density_sequential_adaptive_true":
        # The counts never increase, so only the recorded adaptive reference can select form B.
        dense = _make_density_series_sequential(payloads)
        for row in dense:
            row["finite_subset_point_count"] = 100
        density_settings = payloads["settings.json"]["challenge1"][campaign.STAGE_C1_DENSITY]
        assert density_settings["sample14"]["adaptive_reference"] is False
        density_settings["sample14"]["adaptive_reference"] = True
    elif change == "single_rows_only":
        # Every sequential series keeps one row only, so nothing can be compared.
        sequential = {
            (stage, name)
            for stage, design in payloads["settings.json"]["challenge1"].items()
            for name, row in design.items() if row["reference_policy"] == "sequential"
        }
        for stage, design in summary["challenge1"].items():
            kept, seen = [], set()
            for row in design["frames"]:
                key = (stage, row["set_name"])
                if key in sequential and key in seen:
                    continue
                seen.add(key)
                kept.append(row)
            design["frames"] = kept
    elif change in {"common_sequential_rows_removed", "condition_sequential_rows_removed"}:
        # The settings record a sequential series, but its design has no rows for it.
        stage = common if change == "common_sequential_rows_removed" else campaign.STAGE_C1_CONDITION
        name = "sample8" if change == "common_sequential_rows_removed" else "sample13"
        assert payloads["settings.json"]["challenge1"][stage][name]["reference_policy"] == "sequential"
        design = summary["challenge1"][stage]
        assert any(row["set_name"] == name for row in design["frames"])
        design["frames"] = [row for row in design["frames"] if row["set_name"] != name]
    elif change.startswith("adaptive_"):
        common_settings = payloads["settings.json"]["challenge1"][common]
        sequential_rows = [
            row for design in payloads["settings.json"]["challenge1"].values()
            for row in design.values() if row["reference_policy"] == "sequential"
        ]
        assert all(row["adaptive_reference"] is False for row in sequential_rows)
        if change == "adaptive_true_on_sequential":
            assert common_settings["sample8"]["reference_policy"] == "sequential"
            common_settings["sample8"]["adaptive_reference"] = True
        elif change == "adaptive_true_on_condition_sequential":
            condition_settings = payloads["settings.json"]["challenge1"][campaign.STAGE_C1_CONDITION]
            assert condition_settings["sample13"]["reference_policy"] == "sequential"
            condition_settings["sample13"]["adaptive_reference"] = True
        elif change == "adaptive_true_on_fixed_series_only":
            assert common_settings["sample1"]["reference_policy"] == "fixed"
            common_settings["sample1"]["adaptive_reference"] = True
        elif change == "adaptive_missing_on_sequential":
            for row in sequential_rows:
                row.pop("adaptive_reference")
        elif change == "adaptive_string_on_sequential":
            # Only a recorded True withholds the clause; a true-looking string does not.
            for row in sequential_rows:
                row["adaptive_reference"] = "true"
        else:
            for row in sequential_rows:
                row["adaptive_reference"] = None
    report = _render_new_shape(payloads)
    assert OLD_SEQUENTIAL_UPDATE_NOTE_END not in report
    if change in FORM_A_CHANGES:
        assert SEQUENTIAL_UPDATE_NOTE in report and SEQUENTIAL_UPDATE_NOTE_B not in report
    else:
        assert SEQUENTIAL_UPDATE_NOTE_B in report and SEQUENTIAL_UPDATE_NOTE not in report
        assert "has none in the later images" not in report


def test_sequential_update_note_is_absent_without_a_common_sequential_series():
    payloads = _new_shape_payloads()
    for row in payloads["settings.json"]["challenge1"][public.PUBLIC_C1_COMMON].values():
        row["reference_policy"] = "fixed"
    # A sequential series in another design alone does not add the note.
    assert payloads["settings.json"]["challenge1"][campaign.STAGE_C1_CONDITION]["sample13"][
        "reference_policy"] == "sequential"
    report = _render_new_shape(payloads)
    assert "Sequential update still reports" not in report
    assert "has none in the later images" not in report


def _truth_free_names(report):
    paragraph = next(line for line in report.splitlines() if line.startswith("Sample 13, an experimental"))
    if "Other truth-free common-setting results: " not in paragraph:
        return None
    listed = paragraph.split("Other truth-free common-setting results: ", 1)[1].split(
        " planned point-comparisons;", 1)[0]
    return re.findall(r"Sample (\w+): ", listed)


def test_truth_free_common_setting_list_follows_the_record():
    payloads = _new_shape_payloads()
    groups = payloads["summary.json"]["challenge1"][public.PUBLIC_C1_COMMON]["groups"]
    by_name = {row["set_name"]: row for row in groups}
    expected = sorted(
        (name for name, row in by_name.items()
         if row["quantitative_condition_count"] == 0 and name != "sample13"),
        key=lambda name: (int(re.match(r"sample(\d+)", name).group(1)), name),
    )
    assert expected and by_name["sample13"]["quantitative_condition_count"] == 0
    assert _truth_free_names(_render_new_shape(payloads)) == [name[6:] for name in expected]

    # A series that becomes truth-free joins the list in sample order; sample
    # 11b sorts after 11 and before any larger number.
    by_name["sample3"]["quantitative_condition_count"] = 0
    by_name["sample11b"]["quantitative_condition_count"] = 0
    added = _truth_free_names(_render_new_shape(payloads))
    assert "3" in added and "11b" in added and "13" not in added
    numbers = [(int(re.match(r"\d+", name).group()), name) for name in added]
    assert numbers == sorted(numbers)
    assert added.index("11b") == added.index("11") + 1

    # A series with truth values leaves the list.
    removed_name = expected[-1]
    by_name[removed_name]["quantitative_condition_count"] = 2
    assert removed_name[6:] not in _truth_free_names(_render_new_shape(payloads))

    # No truth-free series besides Sample 13: the list part is dropped.
    for name, row in by_name.items():
        if name != "sample13":
            row["quantitative_condition_count"] = max(row["quantitative_condition_count"], 1)
    empty = _render_new_shape(payloads)
    assert _truth_free_names(empty) is None
    assert (
        "so this is a coverage comparison, not an accuracy comparison. These counts do not identify "
        "the cause of missing results.\n"
    ) in empty


def test_truth_free_common_setting_list_states_each_series_and_the_closing_clause():
    payloads = _new_shape_payloads()
    stage = payloads["summary.json"]["challenge1"][public.PUBLIC_C1_COMMON]
    by_name = {row["set_name"]: row for row in stage["groups"]}
    truth_free = {"sample2", "sample10", "sample11b", "sample13", "sample17"}
    for name, row in by_name.items():
        row["quantitative_condition_count"] = 0 if name in truth_free else 1
    # Each listed series gets three valid of four planned points per target
    # image, so its text is known from the number of its target rows.
    expected_items = []
    for name in ("sample2", "sample10", "sample11b", "sample17"):
        targets = [row for row in stage["frames"]
                   if row["set_name"] == name and row["is_reference_image"] is False]
        assert len(targets) == by_name[name]["planned_comparison_count"] >= 1
        for row in targets:
            row["finite_subset_point_count"] = 3
            row["nominal_requested_subset_point_count"] = 4
        expected_items.append(
            f"Sample {name[6:]}: {3 * len(targets):,} / {4 * len(targets):,} (75.00%)")
    report = _render_new_shape(payloads)
    assert _truth_free_names(report) == ["2", "10", "11b", "17"]
    assert (
        "Other truth-free common-setting results: " + "; ".join(expected_items)
        + " planned point-comparisons; these counts do not identify the cause of missing results.\n"
    ) in report


@pytest.mark.parametrize("damage", [
    "missing_count", "string_count", "true_count", "false_count", "groups_missing",
])
def test_truth_free_common_setting_list_falls_back_to_samples_10_and_11(damage):
    payloads = _new_shape_payloads()
    stage = payloads["summary.json"]["challenge1"][public.PUBLIC_C1_COMMON]
    groups = stage["groups"]
    # The undamaged record lists more than the two fallback names, so the
    # fallback is visible.
    assert _truth_free_names(_render_new_shape(copy.deepcopy(payloads))) != ["10", "11"]
    if damage == "missing_count":
        groups[0].pop("quantitative_condition_count")
    elif damage == "string_count":
        groups[0]["quantitative_condition_count"] = "0"
    elif damage == "true_count":
        groups[0]["quantitative_condition_count"] = True
    elif damage == "false_count":
        groups[0]["quantitative_condition_count"] = False
    else:
        stage.pop("groups")
    assert _truth_free_names(_render_new_shape(payloads)) == ["10", "11"]


def test_mei_processing_and_worked_example_use_the_reference_and_application_names():
    report = _render_new_shape()
    assert (
        "- Metrological efficiency indicator (MEI), Eq. (3) of reference [2], is noise-floor spread × "
        "L10 for displacement (px²), or squared noise-floor spread × L10 for strain (strain²·px). "
        "Smaller is better only within the same quantity and image group. The group value averages the "
        "three lowest exact MEIs (L10 determined within the tested range), as reference [2] does for "
        "each code; bound-only and unavailable values are omitted."
    ) in report
    assert "image condition" not in report
    assert (
        "Processing: Gaussian blur 0.0 px; local contrast enhancement off; static artifact removal "
        "off; GPU analysis off."
    ) in report
    assert "ghost" not in report.casefold()
    assert (
        "[sample1.dicproj](sample1.dicproj) is an image-free numerical worked example of the Sample 1 "
        "results under the common setting. Opened without the images, the application offers "
        "**Show results only**, which shows, plays, and exports these results without a background "
        "image. To display the results over the images, place the separately obtained official images "
        "in a folder named Sample1 beside the project; its first image is the reference."
    ) in report
    assert "To display images and enable playback" not in report


def test_validity_names_both_thresholds_when_the_analysis_threshold_is_not_the_scoring_one():
    payloads = _new_shape_payloads()
    assert "and ZNCC of at least 0.5; this threshold is a SHINARI-2D choice." in _render_new_shape(payloads)
    settings = payloads["settings.json"]
    for row in [*_c1_rows(settings), *settings["challenge2_settings_by_condition"].values()]:
        row["icgn_reject_zncc"] = 0.6
    report = _render_new_shape(payloads)
    assert (
        "A point is valid when the values being scored are finite. With the recorded analysis settings, "
        "a point for which the analysis accepts no match has no value (`icgn_fallback = \"nan\"`); "
        "among its acceptance checks, the final zero-mean normalized cross-correlation (ZNCC) must be "
        "at least 0.6 (`icgn_reject_zncc`). Challenge 2 scoring also requires finite `u` and `v` "
        "and ZNCC of at least 0.5; both thresholds are SHINARI-2D choices. Higher coverage means"
    ) in report
    assert "this threshold is a SHINARI-2D choice" not in report
    assert "is below 0.6" not in report and "leave a point without a value" not in report


@pytest.mark.parametrize(("only", "expected"), [
    ("sample14", "135 / 144 target-image comparisons with known truth values were scored; 9 were "
     "unavailable (the only target image of Sample 14 and all 8 of Sample 15)."),
    ("sample15", "135 / 139 target-image comparisons with known truth values were scored; 4 were "
     "unavailable (all 3 target images of Sample 14 and the only one of Sample 15)."),
])
def test_unavailable_series_with_one_target_image_is_named_in_the_singular(only, expected):
    payloads = _new_shape_payloads()
    summary = payloads["summary.json"]
    common = summary["challenge1"][public.PUBLIC_C1_COMMON]
    targets = [
        row for row in common["frames"]
        if row["set_name"] == only and row["is_reference_image"] is False
    ]
    assert len(targets) > 1 and all(
        row.get("quantitatively_scored") is True and row.get("scoring_status") != "success"
        for row in targets
    )
    # A consistent one-target series: the other target rows are removed, and the
    # group's image and score counts describe the one remaining target image, so
    # the stated total equals the sum of the breakdown.
    kept = min(targets, key=lambda row: row["frame_ordinal"])
    removed = {id(row) for row in targets if row is not kept}
    common["frames"] = [row for row in common["frames"] if id(row) not in removed]
    group = next(row for row in common["groups"] if row["set_name"] == only)
    executed = 1 if kept.get("execution_status") == "success" else 0
    for key, value in {
        "planned_comparison_count": 1, "success_comparison_count": executed,
        "failed_comparison_count": 1 - executed, "quantitative_condition_count": 1,
        "successfully_scored_quantitative_condition_count": 0,
        "failed_quantitative_condition_count": 1,
    }.items():
        if key in group:
            group[key] = value
    report = _render_new_shape(payloads)
    assert expected in report
    assert "all 1 " not in report


def test_report_describes_rmse_points_and_worked_example_as_scored():
    report = _render_new_shape()
    assert (
        "Vector RMSE is sqrt(sum(u error² + v error²) / N_planned), summed over points where both "
        "components are valid."
    ) in report
    assert "RMSE_u" not in report
    assert (
        "In Challenge 2, 94,810 of 94,812 planned central-row points in the deformed images and "
        "71,206 of 71,208 in the undeformed noise-floor images were valid."
    ) in report
    assert (
        "Sample 16 used the separate dense grid: 51,125 / 51,300 point-comparisons were valid."
    ) in report
    assert (
        "[sample1.dicproj](sample1.dicproj) is an image-free numerical worked example of the Sample 1 "
        "results under the common setting. Opened without the images, the application offers "
        "**Show results only**"
    ) in report


def test_vector_rmse_definition_matches_the_scorer():
    import challenge1_core as core

    # u and v are missing at different points, so the component RMSEs do not combine.
    raw = {
        "u": np.array([[1.1, np.nan, 1.2, 1.0]]),
        "v": np.array([[2.0, 2.3, np.nan, 2.1]]),
    }
    scored = core.score_uniform(raw, {"truth_u_px": 1.0, "truth_v_px": 2.0})
    both = np.isfinite(raw["u"]) & np.isfinite(raw["v"])
    expected = math.sqrt(float(np.sum((raw["u"][both] - 1.0) ** 2 + (raw["v"][both] - 2.0) ** 2)) / 4)
    assert scored["vector_rmse_official_planned_denominator_px"] == pytest.approx(expected, abs=1e-15)
    assert scored["vector_valid_point_count"] == 2


def test_dictionary_states_coverage_rows_central_row_noise_and_worked_example_choice():
    dictionary = public.render_data_dictionary()
    _dictionary_definition_row(
        dictionary, "finite_subset_point_count",
        "For a series without truth values, the report's coverage divides the sum of finite points by "
        "the sum of nominal requested points over the target-image rows (`is_reference_image = false`).",
    )
    _dictionary_definition_row(
        dictionary, "noise_sample_std_ddof1",
        "Noise-floor sample spread among valid central-row points; divisor `N_valid − 1`; smaller is better.",
    )
    flat = " ".join(dictionary.split())
    assert (
        "`included_without_images` means `sample1.dicproj` holds the Sample 1 results of the Challenge "
        "1 common setting; the exporter always packages this case and does not select it by its "
        "results. `omitted_incomplete_sample1` means it was not provided because that series was "
        "incomplete."
    ) in flat
    assert "`affine` is first order and `quadratic` is second order. In `summary.json`" in flat
    assert "runs made before this setting was recorded" not in flat


def test_bold_interface_names_match_the_application_english_catalog():
    from src.i18n_catalog import EN

    names = {
        "逐次初期値更新": "Incremental initial guess",
        "大域動き補償": "Global motion prediction",
        "段階的解析を使用": "Use progressive analysis",
        "逐次参照更新": "Incremental correlation",
        "形状関数:": "Shape function:",
        "一次": "First order",
        "二次": "Second order",
    }
    for key, label in names.items():
        assert EN[key] == label, key
    text = _render_new_shape() + "\n" + public.render_data_dictionary()
    for label in names.values():
        assert f"**{label}**" in text, label
    assert "**Progressive analysis**" not in text


def test_raw_array_sentence_excepts_the_worked_example_only_when_it_is_included():
    payloads = _new_shape_payloads()
    included = _render_new_shape(payloads)
    assert (
        "Raw point arrays (other than those in the Sample 1 worked example below) and the full "
        "execution record are not included."
    ) in included
    payloads["summary.json"]["sample1_project"] = {
        "status": "omitted_incomplete_sample1", "fixed_condition": "sample1_common",
    }
    omitted = _render_new_shape(payloads)
    assert "Raw point arrays and the full execution record are not included." in omitted
    assert "worked example below" not in omitted


def test_report_names_the_diagnostic_denominator_and_the_withheld_reference_choice():
    report = _render_new_shape()
    assert (
        "flagged 4 of 94,812 planned central-row points in the deformed images (0.00422%) as "
        "exceeding twice the known amplitude; the 2 unavailable estimates were counted separately."
    ) in report
    assert "deformed-field estimates" not in report
    assert (
        "to that participant's submitted results. It is therefore unclear which of the two a newly "
        "calculated value should be compared with, and this evaluation reports none rather than "
        "choose. The submitted results used for this recomputation are not bundled here,"
    ) in report
    assert "no single reference value could be fixed" not in report


def test_dictionary_states_counts_step_direction_and_density_rows_as_the_scripts_compute_them():
    dictionary = public.render_data_dictionary()
    assert (
        "In the report's Challenge 1 table, the valid / planned counts of an RMSE row are the scored "
        "component's `valid_point_count` and `planned_point_count` summed over the target images; for "
        "vector RMSE they are `vector_valid_point_count` and that count plus "
        "`vector_failed_point_count`. |"
    ) in dictionary
    assert (
        "| `step_bias_px` | Recovered displacement step in Sample 3b (mean `v` on the plateau lower in "
        "the image minus mean `v` on the plateau higher in the image) minus the known step. The "
        "transition band is excluded;"
    ) in dictionary
    assert (
        "| `requested_range_finite_density` | Finite points divided by nominal requested points, given "
        "for each frame row and each group row; higher is better. The denominator includes missing "
        "points. A group value includes the reference row, so it can differ from the report's "
        "target-image coverage. |"
    ) in dictionary
    # The group value includes the reference row, as the dictionary states.
    summary = _new_shape_payloads()["summary.json"]
    stage = summary["challenge1"][public.PUBLIC_C1_COMMON]
    group = next(row for row in stage["groups"] if row["set_name"] == "sample13")
    frames = [row for row in stage["frames"] if row["set_name"] == "sample13"]
    assert "requested_range_finite_density" in frames[0]
    assert group["finite_subset_point_count"] == sum(row["finite_subset_point_count"] for row in frames)
    assert any(row["is_reference_image"] for row in frames)


DICTIONARY_TITLE = "# Reading the SHINARI-2D result files for the public iDICs benchmark"
FAILURE_CATEGORY_NOTE = (
    "can still have `metrics = null` when scoring fails. `failure_category` names the first of these "
    "that applies: `analysis_failed` (the image's analysis did not complete), `score_failed` (its "
    "scoring failed), `no_pointwise_truth` (a target image without truth values; not a failure). It "
    "is `null` when none applies.\n"
)
# Replaced sentence: `no_pointwise_truth` marks a target image for which nothing failed.
OLD_FAILURE_CATEGORY_NOTE = (
    "`failure_category` is `null` when nothing failed; `no_pointwise_truth` marks a target image "
    "without truth values (not a failure), `score_failed` an analyzed image whose scoring failed, and "
    "`analysis_failed` an image whose analysis did not complete."
)
SAMPLE16_BIAS_ROW = (
    "| `primary_mean_horizontal_u` for Sample 16 | `mean_bias_px` is `measured_mean_u_px` (the mean "
    "measured `u` over valid points) minus the commanded stage displacement expressed as image `u`. "
    "The report gives the range of the absolute value of `mean_bias_px` over the target images as the "
    "Sample 16 bias. |\n| `gross_error_count` for Sample 16 |"
)
KNOWN_VALUES_NOTE = (
    "see the result report for any recorded reason. The known values of Challenge 1 (for example a "
    "commanded translation, step, or rotation angle) are not exported; where a `metrics` object gives a "
    "measured value and its error, the known value is the measured value minus the error.\n"
)
SUITE_RECORD_PREFIX = "Validation_Test_Dataset/idics_official_validation_v1/"


def test_dictionary_wording_states_title_status_rows_and_row_meanings():
    dictionary = public.render_data_dictionary()
    assert dictionary.splitlines()[0] == DICTIONARY_TITLE
    assert "Reading the public iDICs result files" not in dictionary
    assert (
        "Bound values are not exported. In `pairs`, the `l10_px` key is present only when the status "
        "is not `null`. The row of a pair whose analysis failed has neither key; all other noise-floor "
        "rows have `spatial_resolution_status = null`. |\n"
    ) in dictionary
    assert (
        "In `pairs`, the `l10_px` key is present only when the status is not `null`; noise-floor rows "
        "always have `spatial_resolution_status = null`, and the row of a pair whose analysis failed "
        "has neither key."
    ) not in dictionary
    assert (
        "Noise-floor rows in `pairs` have `spatial_resolution_status = null` and no `l10_px` key."
    ) not in dictionary
    assert "Noise-floor rows in `pairs` have `spatial_resolution_status = null`" not in dictionary
    assert "noise-floor rows always have" not in dictionary
    assert (
        "| `null` | `null` in `conditions`; no `l10_px` key in `pairs` | No crossing estimate |\n"
    ) in dictionary
    assert "(deformed pair or condition)" not in dictionary
    assert "| Unavailable |" not in dictionary
    assert FAILURE_CATEGORY_NOTE in dictionary
    assert OLD_FAILURE_CATEGORY_NOTE not in dictionary
    assert "when nothing failed" not in dictionary
    assert "analysed" not in dictionary  # US spelling, as in the report and the manual
    assert SAMPLE16_BIAS_ROW in dictionary
    assert (
        "Rotation angle mean and point-mean angle error (measured minus known) use `valid_point_count`;"
    ) in dictionary
    assert "at the stated target angle" not in dictionary
    assert KNOWN_VALUES_NOTE in dictionary
    assert (
        "maximum absolute line bias is the largest absolute line-mean bias among the "
        "`valid_line_count_for_bias` lines whose coordinate lies in the range used for bias (x from 50 "
        "to 1995 px in Sample 14, y from 50 to 945 px in Sample 15, ends included), not an average "
        "across lines. The mean and the maximum are `null` if no line is computable. |"
    ) in dictionary
    assert "official line-cut script" not in dictionary
    assert "These are `null` if no line is computable." not in dictionary


def _assert_challenge2_l10_keys_follow_the_status(summary):
    """`l10_px` exists in a pair row exactly when its status is not null."""

    challenge2 = summary["challenge2"]
    assert challenge2["pairs"] and challenge2["conditions"]
    for row in challenge2["pairs"]:
        where = (row.get("star"), row.get("subset_size"), row.get("pair"))
        assert "spatial_resolution_status" in row, where
        assert ("l10_px" in row) == (row["spatial_resolution_status"] is not None), where
        if row["pair"] == "noise_floor":
            assert row["spatial_resolution_status"] is None, where
    for row in challenge2["conditions"]:
        where = (row.get("star"), row.get("subset_size"))
        assert "spatial_resolution_status" in row and "l10_px" in row, where


def test_bundled_challenge2_rows_carry_l10_px_as_the_dictionary_states():
    _assert_challenge2_l10_keys_follow_the_status(_bundled_payloads()["summary.json"])


@pytest.mark.parametrize("pair", ["deformed", "noise_floor"])
def test_failed_challenge2_pair_row_has_neither_l10_key(pair):
    import score_challenge2

    assert pair in (score_challenge2.PAIR_SPATIAL, score_challenge2.PAIR_NOISE)
    assert score_challenge2.STARS[2].quantity == "displacement"
    job = {"star": 2, "subset_size": 9, "planned_point_count_per_pair": 100,
           "product_grid_point_count_per_pair": 90, "settings": {}}
    row = score_challenge2._failed_pair_row(job, pair, "RecordedAnalysisFailure: synthetic")
    projected = public._pick(row, public.C2_PAIR_KEYS)
    assert projected["pair"] == pair and projected["valid_point_count"] == 0
    assert "l10_px" not in projected
    assert "spatial_resolution_status" not in projected


def test_exported_challenge2_rows_carry_l10_px_as_the_dictionary_states(evidence):
    """The exporter's own pairs rows keep the key rule for every row kind, failed rows included."""

    import score_challenge2

    root, data = evidence
    c2 = data["c2"]
    for job in c2["job_metrics"]:
        job.update(spatial_resolution_status=None, l10_px=None)
    deformed_kinds = (
        {"spatial_resolution_status": "exact_upward_crossing_observed", "l10_px": 30.0},
        {"spatial_resolution_status": "right_censored_beyond_measured_period_range", "l10_px": None},
        {"spatial_resolution_status": None},
    )
    deformed_index = 0
    for row in c2["pair_metrics"]:
        if row["pair"] == "deformed":
            row.update(deformed_kinds[deformed_index % len(deformed_kinds)])
            deformed_index += 1
        else:
            row["spatial_resolution_status"] = None
    # One deformed and one noise-floor row of star 3 become rows of a pair whose analysis failed.
    failed = {}
    for pair in ("deformed", "noise_floor"):
        index = next(
            position for position, row in enumerate(c2["pair_metrics"])
            if row["star"] == 3 and row["pair"] == pair
        )
        job = {"star": 3, "subset_size": c2["pair_metrics"][index]["subset_size"],
               "planned_point_count_per_pair": 100, "product_grid_point_count_per_pair": 90,
               "settings": {}}
        c2["pair_metrics"][index] = score_challenge2._failed_pair_row(
            job, pair, "RecordedAnalysisFailure: synthetic")
        failed[index] = pair
    analyzed_input = [row for index, row in enumerate(c2["pair_metrics"]) if index not in failed]
    assert {row["pair"] for row in analyzed_input} == {"deformed", "noise_floor"}
    assert {row["spatial_resolution_status"] for row in analyzed_input if row["pair"] == "deformed"} == {
        None, "exact_upward_crossing_observed", "right_censored_beyond_measured_period_range"}
    summary = public.build_public_payloads(data, root)["summary.json"]
    pairs = summary["challenge2"]["pairs"]
    assert len(pairs) == len(c2["pair_metrics"])
    for index, pair in failed.items():
        assert pairs[index]["pair"] == pair
        assert "l10_px" not in pairs[index]
        assert "spatial_resolution_status" not in pairs[index]
    analyzed = [row for index, row in enumerate(pairs) if index not in failed]
    _assert_challenge2_l10_keys_follow_the_status(
        {"challenge2": {"pairs": analyzed, "conditions": summary["challenge2"]["conditions"]}})


def test_line_bias_range_in_the_dictionary_matches_the_scoring_code():
    import ast
    from collections import Counter

    import challenge1_core as core

    source = (SUITE / "challenge1_core.py").read_text(encoding="utf-8")
    calls = Counter()
    coordinates = Counter()
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, ast.FunctionDef):
            continue
        for node in ast.walk(function):
            if (isinstance(node, ast.Call)
                    and getattr(node.func, "id", None) == "_official_line_cut_metrics"):
                keywords = {keyword.arg: keyword.value for keyword in node.keywords}
                bounds = node.args[4] if len(node.args) > 4 else keywords["bias_coordinate_bounds"]
                calls[(function.name, ast.literal_eval(bounds))] += 1
                coordinates[(function.name, ast.unparse(node.args[0]))] += 1
    assert calls == Counter({
        ("score_sample14", (50.0, 1995.0)): 2,
        ("score_sample15", (50.0, 945.0)): 2,
    })
    # x in Sample 14 and y in Sample 15, as the dictionary states.
    assert coordinates == Counter({("score_sample14", "ref_x"): 2, ("score_sample15", "ref_y"): 2})
    # Both ends are included; a line just outside is not.
    coordinate = np.repeat([49.5, 50.0, 1995.0, 1995.5], 2)
    line_bias = np.repeat([9.0, 1.0, 2.0, 8.0], 2)
    truth = np.zeros_like(coordinate)
    metrics = core._official_line_cut_metrics(
        coordinate, truth + line_bias, truth, np.ones(coordinate.shape, dtype=bool),
        (50.0, 1995.0), standard_deviation_ddof=1,
    )
    assert metrics["valid_line_count_for_bias"] == 2
    assert metrics["planned_line_count_for_bias"] == 2
    assert metrics["max_abs_line_mean_bias"] == 2.0
    assert metrics["valid_line_count_for_noise"] == 4


def test_dictionary_wording_states_settings_provenance_and_worked_project():
    dictionary = public.render_data_dictionary()
    assert (
        "radius `search_range` of r searches initial template-center offsets from `−r` through `+r` px\n"
        "on each image axis before subpixel refinement; a point whose correlation peak lies on the edge "
        "of that range has no value, except where the image border cuts the search window short. "
        "`icgn_fallback = \"nan\"`\nmeans that a point whose subpixel refinement is not accepted has no "
        "value (no substitute estimate is used); `icgn_reject_zncc` is the lowest final ZNCC that is "
        "accepted. A false value of\n"
    ) in dictionary
    assert "permits an initial template-center offset" not in dictionary
    assert "unsuccessful refinement yields no usable estimate" not in dictionary
    assert "`preprocess_static_layer` enables **Static artifact removal**." in dictionary
    assert "ghost" not in dictionary.casefold()
    assert (
        "`fixed_reference_carryover` (**Incremental initial guess**: with a fixed reference, each "
        "image's search starts from the previous image's solution, and each point's motion is compared "
        "with that of the surrounding points), `global_motion_comp` (**Global motion prediction**), and "
        "`progressive_subset` (**Use progressive analysis**) are true only when that option was used. "
        "`update_reference` is true where `reference_policy` is `sequential` (**Incremental "
        "correlation**). `adaptive_reference` is a retired option kept as recorded.\n"
    ) in dictionary
    assert (
        "`challenge1_protocol_sha256` and `official_input_catalog_sha256` are the\nSHA-256 hashes of the "
        "analysis-time `challenge1_protocol.json` and\n`source_catalog.json`. A copy of either file "
        "matches its recorded hash only if it is byte-identical to the analysis-time file; "
        "analysis-time copies are not bundled separately with these results.\n"
    ) in dictionary
    assert "omits some" not in dictionary
    assert "Verifying a\nhistorical fingerprint" not in dictionary
    assert (
        "original-run identifiers. `analysis_commit` is the commit of the source tree in which the "
        "analysis ran; it identifies that tree and need not exist in the public repository. "
        "`exporter_sha256`\nidentifies the exporter (`export_public_results.py`) that wrote the JSON;"
    ) in dictionary
    assert (
        "When included, `result_frame_count` gives the stored target-frame count, and `official_images` "
        "lists the official image file names: the reference image first, then the target images in "
        "`frame_ordinal` order. The reference image is not embedded;\n"
    ) in dictionary
    assert "in order, the first being the reference image" not in dictionary
    assert "Its reference image is not embedded" not in dictionary


def test_sample1_official_images_are_ordered_whatever_the_row_order(evidence):
    root, fixture_data = evidence
    data = copy.deepcopy(fixture_data)
    frames = data["c1"][campaign.STAGE_C1_COMMON]["frame_scores"]
    positions = [index for index, row in enumerate(frames) if row["set_name"] == "sample1"]
    sample1 = [frames[index] for index in positions]
    assert [row["frame_ordinal"] for row in sample1] == list(range(21))
    # Reverse the rows: the reference row comes last and the targets descend.
    for index, row in zip(positions, reversed(sample1)):
        frames[index] = row
    shuffled_names = [frames[index]["member_path"] for index in positions]
    assert frames[positions[-1]]["is_reference_image"]
    output = root.parent / "project-reordered"
    output.mkdir()
    status = public.write_sample1_project(data, output)
    reference = next(row for row in sample1 if row["is_reference_image"])["member_path"]
    targets = [
        row["member_path"]
        for row in sorted((row for row in sample1 if not row["is_reference_image"]),
                          key=lambda row: row["frame_ordinal"])
    ]
    assert status["status"] == "included_without_images"
    assert status["official_images"] == [reference] + targets
    assert status["official_images"] != shuffled_names
    # The stored results stay in frame_ordinal order (the u value encodes the ordinal).
    with zipfile.ZipFile(output / "sample1.dicproj") as project:
        with np.load(io.BytesIO(project.read("results.npz")), allow_pickle=False) as arrays:
            stored_u = arrays["u"][:, 1, 1]
    assert np.allclose(stored_u, np.arange(1, 21) * np.float32(0.05))
    # The fixture itself is unchanged.
    original = [row for row in fixture_data["c1"][campaign.STAGE_C1_COMMON]["frame_scores"]
                if row["set_name"] == "sample1"]
    assert [row["frame_ordinal"] for row in original] == list(range(21))


def test_update_reference_is_true_exactly_for_the_sequential_reference_policy():
    # The dictionary states this; both runners set update_reference this way.
    import challenge2_definition as c2_definition
    import run_challenge1

    protocol = campaign.load_json(campaign.HERE / "challenge1_protocol.json")
    seen = set()
    for preset_name in protocol["analysis_presets"]:
        for profile in run_challenge1.PROFILES:
            _, settings_by_set = run_challenge1._settings_by_set(
                protocol, preset_name, set(campaign.C1_ALL_SETS), profile, 1)
            for name, row in settings_by_set.items():
                assert row["update_reference"] is (row["reference_policy"] == "sequential"), (
                    preset_name, profile, name)
                seen.add(row["reference_policy"])
    assert seen == {"fixed", "sequential"}
    for profile in c2_definition.STRAIN_PROFILES:
        for job in c2_definition.planned_jobs(strain_profile=profile):
            settings = job["settings"]
            assert settings["reference_policy"] == "fixed", job["job_id"]
            assert settings["update_reference"] is False, job["job_id"]


def test_dictionary_names_every_failure_category_the_exporter_can_emit(evidence):
    root, data = evidence
    frames = data["c1"][campaign.STAGE_C1_COMMON]["frame_scores"]
    sample1 = [row for row in frames if row["set_name"] == "sample1"]
    sample1[1].update(execution_status="failed", score=None,
                      scoring_status="not_computed_execution_failure")
    sample1[2].update(scoring_status="failed", score=None)
    sample1[3].update(quantitatively_scored=False)
    summary = public.build_public_payloads(data, root)["summary.json"]
    emitted = {
        frame["failure_category"]
        for design in summary["challenge1"].values() for frame in design["frames"]
    }
    assert emitted == {None, "analysis_failed", "score_failed", "no_pointwise_truth"}
    common = [
        frame for frame in summary["challenge1"][public.PUBLIC_C1_COMMON]["frames"]
        if frame["set_name"] == "sample1"
    ]
    assert [frame["failure_category"] for frame in common[:4]] == [
        None, "analysis_failed", "score_failed", "no_pointwise_truth",
    ]
    dictionary = public.render_data_dictionary()
    for category in emitted - {None}:
        assert f"`{category}`" in FAILURE_CATEGORY_NOTE, category
    assert FAILURE_CATEGORY_NOTE in dictionary


def test_failure_category_takes_the_first_applicable_category_in_the_dictionary_order():
    def frame(ordinal, *, execution, scoring, reference=False, truth=True):
        return {"set_name": "sample1", "frame_ordinal": ordinal, "is_reference_image": reference,
                "execution_status": execution, "scoring_status": scoring,
                "quantitatively_scored": truth, "member_path": f"frame_{ordinal:02d}.tif",
                "score": None}

    rows = [
        frame(1, execution="failed", scoring="failed"),
        frame(2, execution="success", scoring="failed", truth=False),
        frame(3, execution="success", scoring="success", truth=False),
        frame(0, execution="success", scoring="success", reference=True, truth=False),
        frame(4, execution="success", scoring="success", truth=True),
    ]
    public_rows = public._c1_public({"set_summaries": [], "frame_scores": rows})["frames"]
    assert [row["failure_category"] for row in public_rows] == [
        "analysis_failed", "score_failed", "no_pointwise_truth", None, None,
    ]
    # The dictionary names them in the same order.
    positions = [
        FAILURE_CATEGORY_NOTE.index(f"`{name}`")
        for name in ("analysis_failed", "score_failed", "no_pointwise_truth")
    ]
    assert positions == sorted(positions)


@pytest.mark.parametrize("recorded", ["both", "protocol_only", "none"])
def test_protocol_and_catalog_hashes_use_the_recorded_analysis_time_fingerprints(evidence, recorded):
    root, data = evidence
    fingerprints = {"challenge1_protocol.json": "b" * 64, "source_catalog.json": "c" * 64}
    names = {"both": tuple(fingerprints), "protocol_only": ("challenge1_protocol.json",), "none": ()}
    for name in names[recorded]:
        data["start"]["source_files"].append(
            {"path": SUITE_RECORD_PREFIX + name, "sha256": fingerprints[name]})
    payloads = public.build_public_payloads(data, root)
    settings = payloads["settings.json"]
    keys = {"challenge1_protocol.json": "challenge1_protocol_sha256",
            "source_catalog.json": "official_input_catalog_sha256"}
    for name, key in keys.items():
        beside = campaign.sha256_file(campaign.HERE / name)
        assert beside != fingerprints[name]
        expected = fingerprints[name] if name in names[recorded] else beside
        assert settings[key] == expected, (recorded, name)
    # The values come from the same records that fill provenance.json.
    provenance = {row["name"]: row["sha256"] for row in payloads["provenance.json"]["source_files"]}
    for name in names[recorded]:
        assert provenance[SUITE_RECORD_PREFIX + name] == settings[keys[name]]
