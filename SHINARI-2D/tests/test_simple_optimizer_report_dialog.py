from __future__ import annotations

import dataclasses
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import threading

import pytest
from PySide6.QtWidgets import QComboBox, QLabel, QPushButton, QTableWidget

# Request offscreen Qt rendering unless a platform was explicitly configured.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from src import i18n
from src.core.optimizer_stage2_full_recording import (
    ValidPointCandidate,
    select_complete_valid_point_candidate,
    select_valid_point_plateau,
)
from src.core.simple_optimizer_stage2 import (
    Stage2CandidateEvidence,
    Stage2ModeSummary,
    Stage2NoRecommendationResult,
    Stage2SimpleOptimizationResult,
)
from src.gui import theme
from src.gui.simple_optimizer_report_dialog import (
    _GRAPHIC_CONTRAST,
    _SMALL_TEXT_CONTRAST,
    _contrast_ratio,
    _plateau_y_scale,
    _readable_badge_background,
    _readable_foreground,
    SimpleOptimizerReportDialog,
    render_stage2_html,
    render_stage2_markdown,
    write_stage2_result_bundle,
)


@pytest.fixture(autouse=True)
def _japanese_report_language():
    """Keep display-text assertions independent of the saved app preference."""

    previous = i18n.get_language()
    i18n.set_language("ja")
    try:
        yield
    finally:
        i18n.set_language(previous)


def _mode_summary(
    mode: str,
    classification: str,
    *,
    resolved: int,
    pairs: int,
    valid_points: int,
    points: int,
) -> Stage2ModeSummary:
    quantiles = {
        "finite_count": pairs,
        "median": 0.2,
        "p95": 0.4,
        "maximum": 0.6,
    }
    return Stage2ModeSummary(
        mode=mode,
        classification=classification,
        classification_reason="fixture",
        winning_vote_fraction=0.82,
        pair_count=pairs,
        point_count=points,
        valid_point_count=valid_points,
        valid_point_fraction=valid_points / points,
        resolved_pair_count=resolved,
        resolved_pair_fraction=resolved / pairs,
        maximum_consecutive_unresolved_pairs=3 if resolved < pairs else 0,
        state_counts={
            "neutral": 0,
            "active_classified": resolved,
            "active_ambiguous": 0,
            "qc_invalid": pairs - resolved,
        },
        classification_counts={
            "global_rigid": 0,
            "uniaxial": 0,
            "local": pairs if classification == "local" else 0,
            "mixed": pairs if classification == "mixed" else 0,
            "unknown": 0,
        },
        motion_median_px=dict(quantiles),
        motion_p95_px=dict(quantiles),
        absolute_affine_gradient=dict(quantiles),
        absolute_principal_strain=dict(quantiles),
        local_residual_support_fraction=dict(quantiles),
    )


@pytest.fixture
def stage2_result() -> Stage2SimpleOptimizationResult:
    ratios = {
        7: 0.950,
        9: 0.970,
        11: 0.985,
        13: 0.995,
        15: 0.999,
        17: 0.998,
    }
    selection = select_valid_point_plateau([
        ValidPointCandidate(subset, ratio, True)
        for subset, ratio in ratios.items()
    ])
    assert selection.selected_subset == 13
    candidates = tuple(
        Stage2CandidateEvidence(
            subset_size_px=subset,
            valid_point_count=round(ratio * 10_000),
            expected_point_count=10_000,
            valid_point_ratio=ratio,
            search_resolved=True,
            search_resolution_reason="confirmed",
        )
        for subset, ratio in ratios.items()
    )
    fixed = _mode_summary(
        "fixed",
        "mixed",
        resolved=8_134,
        pairs=10_000,
        valid_points=998_160,
        points=1_000_000,
    )
    adjacent = _mode_summary(
        "adjacent",
        "local",
        resolved=10_000,
        pairs=10_000,
        valid_points=999_999,
        points=1_000_000,
    )
    return Stage2SimpleOptimizationResult(
        source_path="C:/example/images/series_1",
        source_mode="folder",
        analysis_start=0,
        analysis_end=10_001,
        analysis_step=1,
        frame_count=10_001,
        roi_xywh=None,
        selected_subset_size_px=13,
        comparison_step_size_px=19,
        search_range_px=53,
        candidates=candidates,
        plateau_selection=selection,
        fixed_reference=fixed,
        adjacent_reference=adjacent,
        union_resolved_pair_count=10_000,
        union_resolved_pair_fraction=1.0,
        maximum_consecutive_both_unresolved_pairs=0,
        observed_active_deformation_classes=("local", "mixed"),
        reference_mode_interpretation="reference_dependent",
        technical_complete=True,
        scientific_usable_for_stage3_design=True,
        step2_passed=True,
        preliminary_elapsed_seconds=18.4,
        full_recording_elapsed_seconds=425.2,
    )


@pytest.fixture
def no_recommendation_result(
    stage2_result: Stage2SimpleOptimizationResult,
) -> Stage2NoRecommendationResult:
    point_counts = {
        7: (9_500, 10_000),
        9: (9_700, 10_000),
        11: (9_850, 10_000),
        13: (9_950, 10_000),
        15: (9_990, 10_000),
        17: (9_980, 10_000),
    }
    candidates = tuple(
        Stage2CandidateEvidence(
            subset_size_px=subset,
            valid_point_count=valid,
            expected_point_count=expected,
            valid_point_ratio=valid / expected,
            search_resolved=True,
            search_resolution_reason="confirmed",
        )
        for subset, (valid, expected) in point_counts.items()
    )
    selection = select_complete_valid_point_candidate([
        ValidPointCandidate(
            subset_size=subset,
            valid_point_ratio=valid / expected,
            search_resolved=True,
            valid_point_count=valid,
            expected_point_count=expected,
        )
        for subset, (valid, expected) in point_counts.items()
    ])
    assert selection.selected_subset is None
    return Stage2NoRecommendationResult(
        source_path=stage2_result.source_path,
        source_mode=stage2_result.source_mode,
        analysis_start=stage2_result.analysis_start,
        analysis_end=stage2_result.analysis_end,
        analysis_step=stage2_result.analysis_step,
        frame_count=stage2_result.frame_count,
        roi_xywh=stage2_result.roi_xywh,
        comparison_step_size_px=stage2_result.comparison_step_size_px,
        search_range_px=stage2_result.search_range_px,
        candidates=candidates,
        plateau_selection=selection,
        preliminary_elapsed_seconds=stage2_result.preliminary_elapsed_seconds,
    )


def _assert_readable_japanese(text: str) -> None:
    # Check report fixtures for selected UTF-8/Shift-JIS mojibake sequences.
    for fragment in ("縺", "繧", "蜈", "謗｢", "ﾂｱ", "窶・"):
        assert fragment not in text


def test_markdown_is_visual_concise_and_uses_product_setting_names(stage2_result):
    report = render_stage2_markdown(stage2_result)

    _assert_readable_japanese(report)
    assert "# サブセットサイズの比較" in report
    assert "推奨: **サブセット 13×13 px**" in report
    assert "13×13" in report
    assert "11×11" in report
    assert "±53" in report
    assert "10,001" in report
    assert "DIC解析成功率 [%]" in report
    assert "暫定の推奨" in report
    assert "DIC解析成功率が99.0%以上の中から選んだ暫定の値です。" in report
    assert "一部の点で解析に失敗します。" in report
    assert "追跡できた点" not in report
    assert "高いほど良好" in report
    assert "失敗" in report
    assert "分母" in report
    assert "result.json" in report
    assert "```text" in report
    assert report.count("推奨") == 1
    assert "推奨の根拠" not in report
    assert "推奨値:" not in report
    for internal_word in (
        "工程", "STAGE", "Stage", "条件内", "対象外",
    ):
        assert internal_word not in report


def test_html_is_standalone_visual_and_has_no_wide_table(stage2_result):
    result = dataclasses.replace(
        stage2_result,
        source_path="C:/計測 & 比較/sample_a/series_1 & comparison",
    )
    report = render_stage2_html(result)
    assert "暫定の推奨" in report

    _assert_readable_japanese(report)
    assert report.startswith("<!doctype html>")
    assert '<html lang="ja">' in report
    assert '<meta charset="utf-8">' in report
    assert "series_1 &amp; comparison" in report
    assert "C:/" not in report
    assert "計測" not in report
    assert "sample_a/" not in report
    assert "13×13" in report
    assert "11×11" in report
    assert "±53" in report
    assert "<svg" in report
    assert "<polyline" in report
    assert '<div class="choices">' in report
    assert "<table" not in report
    assert "DIC解析成功率, %" in report
    assert "サブセットサイズ, px" in report
    assert report.count('class="axis"') >= 2
    y_ticks = re.findall(r'class="axis-text y-tick"[^>]*font-size="([\d.]+)"', report)
    assert 3 <= len(y_ticks) <= 5
    assert len(y_ticks) == len(_plateau_y_scale(tuple(result.candidates))[2])
    assert min(map(float, y_ticks)) >= 12.0  # 12 px = 9 pt
    x_tick_positions = [
        float(value) for value in re.findall(
            r'class="axis-text x-tick" x="([\d.]+)"', report)
    ]
    assert all(
        right - left >= 52.0
        for left, right in zip(x_tick_positions, x_tick_positions[1:])
    )
    assert "svg .plot-bg{fill:#fff}" in report
    assert "svg .axis{stroke:#000}" in report
    assert "svg .axis-text{fill:#000}" in report
    assert report.count("推奨") == 1
    assert "解析パラメータの比較" not in report
    assert "選び方" not in report
    assert "result.json" not in report
    assert "失敗" in report
    assert "分母" in report
    assert "DIC解析成功率 [%]" in report
    assert "横変位 u・縦変位 v・相関値が有限" in report
    assert "相関値0.60以上" in report
    assert "探索端でない" in report
    assert "近傍から離れた外れ値" in report
    assert "未反映" in report
    assert "追跡できた点" not in report
    for internal_word in (
        "工程", "STAGE", "Stage", "条件内", "対象外",
    ):
        assert internal_word not in report
    for tag in ("title", "span", "strong", "section", "div", "footer"):
        opening = len(re.findall(rf"<{tag}(?:\s|>)", report))
        closing = report.count(f"</{tag}>")
        assert opening == closing, f"unbalanced <{tag}>: {opening} != {closing}"


def test_html_dense_candidates_keep_x_tick_labels_apart(stage2_result):
    subsets = tuple(range(7, 50, 2))
    ratios = tuple(0.94 + 0.06 * index / (len(subsets) - 1)
                   for index in range(len(subsets)))
    selection = select_valid_point_plateau([
        ValidPointCandidate(subset, ratio, True)
        for subset, ratio in zip(subsets, ratios)
    ])
    candidates = tuple(
        Stage2CandidateEvidence(
            subset_size_px=subset,
            valid_point_count=round(ratio * 10_000),
            expected_point_count=10_000,
            valid_point_ratio=ratio,
            search_resolved=True,
            search_resolution_reason="confirmed",
        )
        for subset, ratio in zip(subsets, ratios)
    )
    result = dataclasses.replace(
        stage2_result,
        selected_subset_size_px=selection.selected_subset,
        candidates=candidates,
        plateau_selection=selection,
    )

    report = render_stage2_html(result)
    positions = [
        float(value) for value in re.findall(
            r'class="axis-text x-tick" x="([\d.]+)"', report)
    ]

    assert positions[0] == pytest.approx(90.0)
    assert positions[-1] == pytest.approx(756.0)
    assert all(
        right - left >= 52.0
        for left, right in zip(positions, positions[1:])
    )


def test_complete_point_selection_reports_the_smallest_complete_subset(
    stage2_result,
):
    point_counts = {
        7: (9_999, 10_000),
        9: (10_000, 10_000),
        11: (10_000, 10_000),
    }
    selection = select_complete_valid_point_candidate([
        ValidPointCandidate(
            subset_size=subset,
            valid_point_ratio=valid / expected,
            search_resolved=True,
            valid_point_count=valid,
            expected_point_count=expected,
        )
        for subset, (valid, expected) in point_counts.items()
    ])
    candidates = tuple(
        Stage2CandidateEvidence(
            subset_size_px=subset,
            valid_point_count=valid,
            expected_point_count=expected,
            valid_point_ratio=valid / expected,
            search_resolved=True,
            search_resolution_reason="confirmed",
        )
        for subset, (valid, expected) in point_counts.items()
    )
    result = dataclasses.replace(
        stage2_result,
        selected_subset_size_px=9,
        candidates=candidates,
        plateau_selection=selection,
    )

    markdown = render_stage2_markdown(result)
    html = render_stage2_html(result)

    explanation = "全予定点で解析に成功した候補のうち、最小のサブセットです。"
    assert explanation in markdown
    assert explanation in html
    assert "推奨: **サブセット 9×9 px**" in markdown


def test_no_recommendation_reports_keep_all_measured_candidates_visible(
    no_recommendation_result,
):
    markdown = render_stage2_markdown(no_recommendation_result)
    html = render_stage2_html(no_recommendation_result)
    explanation = (
        "この保存結果の規則では、全予定点を解析できる候補がなかったため、"
        "サブセットは推奨していません。"
    )

    for report in (markdown, html):
        assert "推奨なし" in report
        assert explanation in report
        assert "None" not in report
        assert "0×0" not in report
        assert "推奨:" not in report
        for row in no_recommendation_result.candidates:
            assert f"{row.subset_size_px}×{row.subset_size_px}" in report
            assert f"{row.valid_point_ratio * 100.0:.3f}%" in report
    assert "```text" in markdown
    assert "入力範囲:" in markdown
    assert "解析画像:" not in markdown
    assert "<svg" in html
    assert html.count('class="choice"') == len(
        no_recommendation_result.candidates)
    warning_badge = _readable_badge_background(
        theme.c("status_warn"), theme.c("on_accent"))
    assert f"background:{warning_badge};color:{theme.c('on_accent')}" in html


@pytest.mark.parametrize(
    ("ratios", "expected"),
    (
        (
            (0.980, 0.985, 0.989),
            "DIC解析成功率が99.0%に達する候補がなかったため、"
            "サブセットは推奨していません。",
        ),
        (
            (1.000, 1.000),
            "より大きい探索確認済み候補を2件以上比較できなかったため、"
            "サブセットは推奨していません。",
        ),
        (
            (0.990, 0.999, 1.000),
            "大きい候補の最高成功率を下回る幅が0.500パーセントポイント以内に収まる候補が"
            "なかったため、サブセットは推奨していません。",
        ),
    ),
)
def test_current_no_recommendation_explains_the_failed_selection_condition(
    no_recommendation_result,
    ratios,
    expected,
):
    sizes = tuple(7 + 2 * index for index in range(len(ratios)))
    selection = select_valid_point_plateau(tuple(
        ValidPointCandidate(size, ratio, True)
        for size, ratio in zip(sizes, ratios)
    ))
    candidates = tuple(
        Stage2CandidateEvidence(
            subset_size_px=size,
            valid_point_count=round(ratio * 10_000),
            expected_point_count=10_000,
            valid_point_ratio=ratio,
            search_resolved=True,
            search_resolution_reason="confirmed",
        )
        for size, ratio in zip(sizes, ratios)
    )
    result = dataclasses.replace(
        no_recommendation_result,
        candidates=candidates,
        plateau_selection=selection,
    )

    assert selection.selected_subset is None
    assert expected in render_stage2_markdown(result)
    assert expected in render_stage2_html(result)


def test_failed_full_recording_explains_sample_size_and_unclassified_motion(stage2_result):
    for changes, explanation in (
        ({"pair_count": 1}, "画像が2枚"),
        ({"classification": "unknown", "state_counts": {"active_ambiguous": 2}},
         "変形の種類を特定できず"),
    ):
        adjacent = dataclasses.replace(stage2_result.adjacent_reference, **changes)
        result = dataclasses.replace(stage2_result, step2_passed=False, adjacent_reference=adjacent)
        assert explanation in render_stage2_markdown(result)
        assert explanation in render_stage2_html(result)


def test_failed_full_recording_is_reported_as_no_recommendation(stage2_result):
    result = dataclasses.replace(stage2_result, step2_passed=False)
    explanation = (
        "代表画像では候補を選べましたが、全画像確認に合格しなかったため、"
        "サブセットは推奨していません。"
    )

    for report in (render_stage2_markdown(result), render_stage2_html(result)):
        assert "推奨なし" in report
        assert explanation in report
        assert "推奨:" not in report


def test_no_recommendation_explains_an_unresolved_search_range(
    no_recommendation_result,
):
    candidates = tuple(
        dataclasses.replace(row, search_resolved=False)
        for row in no_recommendation_result.candidates
    )
    selection = select_complete_valid_point_candidate(tuple(
        ValidPointCandidate(
            subset_size=row.subset_size_px,
            valid_point_ratio=row.valid_point_ratio,
            search_resolved=False,
            valid_point_count=row.valid_point_count,
            expected_point_count=row.expected_point_count,
        )
        for row in candidates
    ))
    result = dataclasses.replace(
        no_recommendation_result,
        candidates=candidates,
        plateau_selection=selection,
    )
    assert selection.reason == "no_search_resolved_candidate"

    explanation = (
        "探索範囲を確認できなかったため、サブセットは推奨していません。"
    )
    assert explanation in render_stage2_markdown(result)
    assert explanation in render_stage2_html(result)


def test_saved_reports_follow_english_language_without_japanese_text(
    stage2_result,
):
    i18n.set_language("en")
    markdown = render_stage2_markdown(stage2_result)
    html = render_stage2_html(stage2_result)

    assert '<html lang="en">' in html
    assert not re.search(r"[ぁ-んァ-ヶ一-龯]", markdown)
    assert not re.search(r"[ぁ-んァ-ヶ一-龯]", html)


def test_no_recommendation_reports_follow_english_language(
    no_recommendation_result,
):
    i18n.set_language("en")
    markdown = render_stage2_markdown(no_recommendation_result)
    html = render_stage2_html(no_recommendation_result)

    assert "No recommendation" in markdown
    assert "No recommendation" in html
    assert not re.search(r"[ぁ-んァ-ヶ一-龯]", markdown)
    assert not re.search(r"[ぁ-んァ-ヶ一-龯]", html)


def test_repeated_bundle_saves_use_distinct_directories_and_round_trip(
    tmp_path: Path,
    stage2_result,
):
    first = write_stage2_result_bundle(stage2_result, tmp_path)
    second = write_stage2_result_bundle(stage2_result, tmp_path)

    assert first != second
    assert first.parent == tmp_path
    assert second.parent == tmp_path
    assert {path.name for path in first.iterdir()} == {
        "result.json",
        "report.md",
        "report.html",
    }
    payload = json.loads((first / "result.json").read_text(encoding="utf-8"))
    assert payload["schema"] == "shinari/simple-optimizer-stage2-result/2"
    assert len(payload["result_sha256"]) == 64
    restored = Stage2SimpleOptimizationResult.from_json(
        (first / "result.json").read_text(encoding="utf-8"))
    assert restored.to_public_dict() == stage2_result.to_public_dict()
    assert payload["selected_subset_size_px"] == 13
    assert payload["search_range_px"] == 53
    assert payload["frame_count"] == 10_001
    assert (first / "report.md").read_text(
        encoding="utf-8") == render_stage2_markdown(stage2_result)
    assert (first / "report.html").read_text(
        encoding="utf-8") == render_stage2_html(stage2_result)
    assert not tuple(tmp_path.glob(".tmp_*"))


def test_no_recommendation_bundle_preserves_json_and_visual_reports(
    tmp_path: Path,
    no_recommendation_result,
):
    bundle = write_stage2_result_bundle(no_recommendation_result, tmp_path)

    assert json.loads((bundle / "result.json").read_text(
        encoding="utf-8")) == json.loads(no_recommendation_result.to_json())
    restored = Stage2NoRecommendationResult.from_json(
        (bundle / "result.json").read_text(encoding="utf-8"))
    assert restored.to_public_dict() == no_recommendation_result.to_public_dict()
    assert (bundle / "report.md").read_text(
        encoding="utf-8") == render_stage2_markdown(no_recommendation_result)
    assert (bundle / "report.html").read_text(
        encoding="utf-8") == render_stage2_html(no_recommendation_result)
    assert not tuple(tmp_path.glob(".tmp_*"))


def test_concurrent_bundle_publication_preserves_both_complete_results(
    tmp_path: Path,
    stage2_result,
    monkeypatch,
):
    """Two synchronized saves retain both result bundles under distinct names."""

    from src.gui import simple_optimizer_report_dialog as report_module

    original_write = report_module._write_text_fsynced
    ready = threading.Barrier(2)
    per_thread = threading.local()

    class _FixedDatetime:
        @classmethod
        def now(cls):
            return type("_FixedNow", (), {
                "strftime": lambda self, _format: "20260815_123456",
            })()

    def synchronized_write(path: Path, text: str) -> None:
        original_write(path, text)
        count = int(getattr(per_thread, "count", 0)) + 1
        per_thread.count = count
        if count == 3:
            # Both staging directories are complete before either rename, so
            # both publishers contend for the unsuffixed final name.
            ready.wait(timeout=10.0)

    monkeypatch.setattr(
        report_module, "_write_text_fsynced", synchronized_write)
    monkeypatch.setattr(report_module, "datetime", _FixedDatetime)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = tuple(
            executor.submit(
                report_module.write_stage2_result_bundle,
                stage2_result,
                tmp_path,
            )
            for _ in range(2)
        )
        published = tuple(future.result(timeout=20.0) for future in futures)

    assert len(set(published)) == 2
    assert {path.name for path in published} == {
        "series_1_20260815_123456",
        "series_1_20260815_123456_01",
    }
    for bundle in published:
        assert bundle.is_dir()
        assert {path.name for path in bundle.iterdir()} == {
            "result.json", "report.md", "report.html",
        }
        restored = Stage2SimpleOptimizationResult.from_json(
            (bundle / "result.json").read_text(encoding="utf-8"))
        assert restored.to_public_dict() == stage2_result.to_public_dict()
    assert not tuple(tmp_path.glob(".tmp_*"))


def test_bundle_rejects_redirecting_output_root_before_writing(
    tmp_path: Path,
    stage2_result,
    monkeypatch,
):
    """Reject an output root identified as a symlink or junction."""

    actual = tmp_path / "actual"
    actual.mkdir()
    redirected = tmp_path / "redirected"
    try:
        redirected.symlink_to(actual, target_is_directory=True)
    except (NotImplementedError, OSError):
        # Windows installations without developer-mode symlink permission can
        # still exercise the junction branch without creating a real reparse
        # point that a test cleanup routine might follow.
        redirected.mkdir()
        original_is_junction = getattr(Path, "is_junction", lambda _self: False)
        monkeypatch.setattr(
            Path,
            "is_junction",
            lambda self: bool(
                self == redirected or original_is_junction(self)),
            raising=False,
        )

    with pytest.raises(OSError, match="symbolic link or junction"):
        write_stage2_result_bundle(stage2_result, redirected)

    assert tuple(actual.iterdir()) == ()


def test_bundle_rejects_redirecting_output_ancestor_before_mkdir(
    tmp_path: Path,
    stage2_result,
    monkeypatch,
):
    """Reject a linked ancestor before creating the report directory."""

    actual_parent = tmp_path / "actual_parent"
    actual_parent.mkdir()
    redirected_parent = tmp_path / "redirected_parent"
    try:
        redirected_parent.symlink_to(
            actual_parent, target_is_directory=True)
    except (NotImplementedError, OSError):
        redirected_parent.mkdir()
        original_is_junction = getattr(Path, "is_junction", lambda _self: False)
        monkeypatch.setattr(
            Path,
            "is_junction",
            lambda self: bool(
                self == redirected_parent or original_is_junction(self)),
            raising=False,
        )
    output_root = redirected_parent / "new_reports"

    with pytest.raises(OSError, match="symbolic link or junction"):
        write_stage2_result_bundle(stage2_result, output_root)

    assert not (actual_parent / "new_reports").exists()


def test_current_schema_without_provenance_is_not_called_legacy(
    app,
    tmp_path: Path,
    stage2_result,
):
    """Missing provenance is described neutrally when the schema is current."""

    payload = json.loads(stage2_result.to_json())
    assert payload["schema"] == "shinari/simple-optimizer-stage2-result/2"
    restored = Stage2SimpleOptimizationResult.from_json(
        stage2_result.to_json())
    assert restored.input_content_sha256 == ""

    markdown = render_stage2_markdown(restored)
    html = render_stage2_html(restored)
    assert "旧形式" not in markdown
    assert "旧形式" not in html
    assert "入力照合記録がない保存結果" in markdown
    assert "入力照合記録がない保存結果" not in html

    dialog = SimpleOptimizerReportDialog()
    try:
        dialog.set_result(restored, bundle_dir=tmp_path)
        assert "旧形式" not in dialog._record_label.text()
        assert dialog._record_label.text() == ""
        assert dialog._record_label.isHidden()
        assert dialog._record_label.toolTip() == str(tmp_path)
    finally:
        dialog.close()


@pytest.mark.parametrize("oversized_field", ("result", "plateau"))
def test_saved_result_candidate_cap_rejects_before_plateau_recalculation(
    stage2_result,
    monkeypatch,
    oversized_field: str,
):
    """Reject 257 saved candidates before calling the plateau selector."""

    from src.core import simple_optimizer_stage2 as stage2_module

    payload = json.loads(stage2_result.to_json())
    if oversized_field == "result":
        payload["candidates"] = [payload["candidates"][0]] * 257
    else:
        payload["plateau_selection"]["candidates"] = [
            payload["plateau_selection"]["candidates"][0]
        ] * 257
    unhashed = dict(payload)
    unhashed.pop("result_sha256")
    payload["result_sha256"] = stage2_module._canonical_sha256(unhashed)
    monkeypatch.setattr(
        stage2_module,
        "select_valid_point_plateau",
        lambda *_args, **_kwargs: pytest.fail(
            "oversized candidate data must be rejected before recalculation"),
    )

    with pytest.raises(ValueError, match="too many candidates"):
        Stage2SimpleOptimizationResult.from_json(json.dumps(payload))


def test_dialog_offers_every_evaluated_subset_and_emits_the_user_choice(
    app,
    tmp_path: Path,
    stage2_result,
):
    dialog = SimpleOptimizerReportDialog()
    try:
        dialog.set_result(stage2_result, bundle_dir=tmp_path)
        dialog.show()
        app.processEvents()

        assert dialog.windowTitle() == "サブセットサイズの比較"
        assert dialog._title.text() == "サブセットサイズの比較"
        assert "推奨: 13×13 px" in dialog._interpretation.text()
        assert dialog.available_subset_sizes_px == (7, 9, 11, 13, 15, 17)
        assert dialog.selected_subset_size_px == 13
        assert dialog._chooser_label.text() == "比較するサブセット"
        assert dialog._subset_combo.accessibleName() == "比較するサブセット"
        assert "推奨" not in dialog._subset_combo.currentText()
        assert dialog._chart._result is stage2_result
        assert dialog._chart._selected_subset_size_px == 13

        chosen_index = dialog._subset_combo.findData(11)
        assert chosen_index >= 0
        dialog._subset_combo.setCurrentIndex(chosen_index)
        app.processEvents()
        assert dialog.selected_subset_size_px == 11
        assert dialog._chart._selected_subset_size_px == 11
        assert "11×11" in dialog._start_stage3.text()

        dialog._chart.subset_selected.emit(17)
        assert dialog.selected_subset_size_px == 17
        assert dialog._chart._selected_subset_size_px == 17

        emitted: list[int] = []
        dialog.stage3_requested.connect(emitted.append)
        dialog.set_stage3_start_enabled(True)
        dialog._start_stage3.click()
        assert emitted == [17]

        assert not dialog.grab().isNull()
        assert not hasattr(dialog, "_apply")
    finally:
        dialog.close()


def test_no_recommendation_dialog_blocks_next_comparison_requests(
    app,
    tmp_path: Path,
    no_recommendation_result,
):
    dialog = SimpleOptimizerReportDialog()
    try:
        dialog.set_result(no_recommendation_result, bundle_dir=tmp_path)
        dialog.resize(820, 620)
        dialog.show()
        app.processEvents()

        explanation = (
            "この保存結果の規則では、全予定点を解析できる候補がなかったため、"
            "サブセットは推奨していません。"
        )
        assert dialog._badge.text() == "推奨なし"
        warning_badge = _readable_badge_background(
            theme.c("status_warn"), theme.c("on_accent"))
        assert f"background:{warning_badge}" in dialog._badge.styleSheet()
        assert dialog._interpretation.text() == explanation
        assert dialog._interpretation.text().count("\n") == 0
        assert dialog._chooser_label.text() == "比較するサブセット"
        assert dialog.available_subset_sizes_px == (7, 9, 11, 13, 15, 17)
        assert "95.000%" in dialog._subset_combo.itemText(0)
        assert "99.900%" in dialog._subset_combo.itemText(4)
        assert dialog._chart._result is no_recommendation_result
        assert no_recommendation_result.selected_subset_size_px is None
        assert not dialog._start_stage3.isEnabled()
        assert dialog._overview_scroll.horizontalScrollBar().maximum() == 0
        initial_chart = dialog._chart.grab().toImage()

        chosen_index = dialog._subset_combo.findData(15)
        dialog._subset_combo.setCurrentIndex(chosen_index)
        app.processEvents()
        assert dialog.selected_subset_size_px == 15
        assert dialog._chart._selected_subset_size_px == 15
        assert dialog._chart._result.selected_subset_size_px is None
        assert dialog._chart.grab().toImage() != initial_chart

        emitted: list[int] = []
        dialog.stage3_requested.connect(emitted.append)
        dialog.set_stage3_start_enabled(True)
        assert not dialog._start_stage3.isEnabled()
        assert dialog._start_stage3.toolTip() == explanation
        dialog._start_stage3.click()
        dialog._request_next_comparison()
        assert emitted == []

        assert dialog._save_html.isEnabled()
        assert dialog._save_json.isEnabled()
        assert not dialog.grab().isNull()
    finally:
        dialog.close()


def test_dialog_does_not_call_failed_full_recording_a_recommendation(
    app,
    stage2_result,
):
    result = dataclasses.replace(stage2_result, step2_passed=False)
    dialog = SimpleOptimizerReportDialog()
    try:
        dialog.set_result(result)
        dialog.show()
        app.processEvents()

        assert dialog._badge.text() == "推奨なし"
        assert dialog._interpretation.text() == (
            "代表画像では候補を選べましたが、全画像確認に合格しなかったため、"
            "サブセットは推奨していません。"
        )
        assert dialog.selected_subset_size_px == 13
        dialog.set_stage3_start_enabled(True)
        assert not dialog._start_stage3.isEnabled()
    finally:
        dialog.close()


def test_dialog_restores_only_a_subset_evaluated_in_this_result(
    app,
    stage2_result,
):
    dialog = SimpleOptimizerReportDialog()
    try:
        dialog.set_result(stage2_result)

        dialog.set_selected_subset(11)
        assert dialog.selected_subset_size_px == 11
        assert dialog._chart._selected_subset_size_px == 11

        with pytest.raises(ValueError, match="was not evaluated"):
            dialog.set_selected_subset(19)
        assert dialog.selected_subset_size_px == 11
    finally:
        dialog.close()


def test_dialog_visible_copy_uses_no_internal_workflow_words(
    app,
    stage2_result,
):
    dialog = SimpleOptimizerReportDialog()
    try:
        dialog.set_result(stage2_result)
        dialog.show()
        app.processEvents()

        visible_text = [dialog.windowTitle()]
        for widget_type in (QLabel, QPushButton):
            for widget in dialog.findChildren(widget_type):
                if not widget.isVisible():
                    continue
                assert widget.text().count("\n") <= 1
                visible_text.append(widget.text())
        for combo in dialog.findChildren(QComboBox):
            visible_text.extend(
                combo.itemText(index) for index in range(combo.count()))
        joined = "\n".join(visible_text)
        assert "暫定の推奨" in dialog._interpretation.text()
        for internal_word in (
            "工程", "STAGE", "Stage", "条件内", "対象外",
        ):
            assert internal_word not in joined
        assert "サブセット" in joined
        assert "探索範囲" in joined
        assert "DIC解析成功率 [%]" in joined
        assert "追跡できた点" not in joined
        assert joined.count("推奨") == 1
        assert "解析パラメータの比較" not in joined
        metric_tooltip = dialog._metric_definition.toolTip()
        assert metric_tooltip.count("\n") == 1
        assert "デジタル画像相関（DIC）" in metric_tooltip
        assert "横変位 u・縦変位 v・相関値が有限" in metric_tooltip
        assert "相関値0.60以上" in metric_tooltip
        assert "探索端でない" in metric_tooltip
        assert "近傍から離れた外れ値" in metric_tooltip
        assert "未反映" in metric_tooltip
        assert not dialog.findChildren(QTableWidget)
    finally:
        dialog.close()


def test_dialog_stays_within_compact_requested_size_and_scrolls_overview(
    app,
    tmp_path: Path,
    stage2_result,
):
    dialog = SimpleOptimizerReportDialog()
    try:
        dialog.set_result(stage2_result, bundle_dir=tmp_path)
        dialog.resize(820, 620)
        dialog.show()
        app.processEvents()

        assert dialog.width() == 820
        assert dialog.height() == 620
        assert dialog._overview_scroll.horizontalScrollBar().maximum() == 0
        assert dialog._subset_combo.isVisible()
        assert dialog._start_stage3.isVisible()
        assert dialog._save_html.isVisible()
        assert dialog._save_json.isVisible()
        assert dialog._record_label.toolTip() == str(tmp_path)
        assert dialog._record_label.isHidden()
        assert dialog._chart._label_font().pointSizeF() >= 9.0
        assert dialog._chart._plot_area().bottom() <= dialog._chart.height() - 60
    finally:
        dialog.close()


@pytest.mark.parametrize("theme_id", tuple(theme.THEMES))
def test_report_small_text_and_status_contrast_in_every_theme(
    app,
    stage2_result,
    no_recommendation_result,
    theme_id: str,
):
    """Check report text, graph colors, and status badges against contrast targets."""

    previous = theme.current_theme().id
    theme.set_theme(theme_id)
    colors = theme.current_theme()
    try:
        small_base = _readable_foreground(colors.text_muted, colors.bg_base)
        small_panel = _readable_foreground(colors.text_muted, colors.bg_panel)
        small_alt = _readable_foreground(colors.text_muted, colors.bg_alt)
        for foreground, background, use in (
            (small_base, colors.bg_base, "base supplementary text"),
            (small_panel, colors.bg_panel, "panel supplementary text"),
            (small_alt, colors.bg_alt, "card and chart supplementary text"),
        ):
            ratio = _contrast_ratio(foreground, background)
            assert ratio >= _SMALL_TEXT_CONTRAST, (
                f"{theme_id} {use}: {ratio:.3f} < "
                f"{_SMALL_TEXT_CONTRAST:.1f}"
            )

        # Check graph colors against the WCAG 1.4.11 threshold of 3:1.
        for foreground, use in (
            (colors.accent_bright, "resolved curve and points"),
            (colors.status_warn, "unresolved point outline"),
        ):
            ratio = _contrast_ratio(foreground, colors.bg_alt)
            assert ratio >= _GRAPHIC_CONTRAST, (
                f"{theme_id} {use}: {ratio:.3f} < {_GRAPHIC_CONTRAST:.1f}"
            )

        dialog = SimpleOptimizerReportDialog()
        try:
            assert small_base in dialog._subtitle.styleSheet()
            assert not hasattr(dialog, "_eyebrow")

            for passed, status_background in (
                (True, colors.status_ok),
                (False, colors.status_error),
            ):
                result = dataclasses.replace(stage2_result, step2_passed=passed)
                badge = _readable_badge_background(
                    status_background, colors.on_accent)
                text_ratio = _contrast_ratio(colors.on_accent, badge)
                shape_ratio = _contrast_ratio(badge, colors.bg_base)
                assert text_ratio >= _SMALL_TEXT_CONTRAST, (
                    f"{theme_id} status text: {text_ratio:.3f} < "
                    f"{_SMALL_TEXT_CONTRAST:.1f}"
                )
                assert shape_ratio >= _GRAPHIC_CONTRAST, (
                    f"{theme_id} status badge: {shape_ratio:.3f} < "
                    f"{_GRAPHIC_CONTRAST:.1f}"
                )

                report = render_stage2_html(result)
                assert f"--muted-base:{small_base}" in report
                assert f"--muted-panel:{small_panel}" in report
                assert f"background:{badge};color:{colors.on_accent}" in report
                assert f'fill="{small_alt}"' in report
                assert "svg .axis{stroke:#000}" in report

                dialog.set_result(result)
                assert f"background:{badge}" in dialog._badge.styleSheet()
                assert f"color:{colors.on_accent}" in dialog._badge.styleSheet()

            warning_badge = _readable_badge_background(
                colors.status_warn, colors.on_accent)
            assert _contrast_ratio(
                colors.on_accent, warning_badge) >= _SMALL_TEXT_CONTRAST
            assert _contrast_ratio(
                warning_badge, colors.bg_base) >= _GRAPHIC_CONTRAST
            warning_report = render_stage2_html(no_recommendation_result)
            assert (
                f"background:{warning_badge};color:{colors.on_accent}"
                in warning_report
            )
            dialog.set_result(no_recommendation_result)
            assert f"background:{warning_badge}" in dialog._badge.styleSheet()
        finally:
            dialog.close()
    finally:
        theme.set_theme(previous)


def _result_with_recommendation_counts(base, rows, *, legacy_plateau=False):
    from src.core.simple_optimizer_stage2 import _select_recommended_subset

    points = [ValidPointCandidate(
        subset_size=subset, valid_point_ratio=valid / expected,
        search_resolved=True, valid_point_count=valid, expected_point_count=expected,
    ) for subset, valid, expected in rows]
    selection = (select_valid_point_plateau(points) if legacy_plateau
                 else _select_recommended_subset(points))
    candidates = tuple(Stage2CandidateEvidence(
        subset_size_px=subset, valid_point_count=valid, expected_point_count=expected,
        valid_point_ratio=valid / expected, search_resolved=True,
        search_resolution_reason="confirmed",
    ) for subset, valid, expected in rows)
    return dataclasses.replace(base, selected_subset_size_px=selection.selected_subset,
                               candidates=candidates, plateau_selection=selection)


@pytest.mark.parametrize("rows, provisional", [
    (((7, 9950, 10000), (9, 9970, 10000), (11, 9980, 10000)), True),
    (((7, 9999, 10000), (9, 10000, 10000), (11, 10000, 10000)), False),
], ids=["C", "A"])
def test_provisional_recommendation_is_labelled(app, stage2_result, rows, provisional):
    result = _result_with_recommendation_counts(stage2_result, rows)
    dialog = SimpleOptimizerReportDialog()
    try:
        dialog.set_result(result)
        outputs = (render_stage2_markdown(result), render_stage2_html(result),
                   dialog._interpretation.text())
        for output in outputs:
            if provisional:
                assert "暫定の推奨" in output
                assert (
                    "全予定点で解析に成功する候補がなかったため、DIC解析成功率が99.0%以上の中から"
                    "選んだ暫定の値です。一部の点で解析に失敗します。"
                ) in output
            else:
                assert "暫定" not in output
                assert "全予定点で解析に成功した候補のうち、最小のサブセットです。" in output
    finally:
        dialog.close()


def test_saved_plateau_result_with_full_success_keeps_the_plain_label(app, stage2_result):
    result = _result_with_recommendation_counts(
        stage2_result, ((7, 10000, 10000), (9, 10000, 10000), (11, 10000, 10000)),
        legacy_plateau=True,
    )
    assert result.plateau_selection.reason == "smallest_candidate_on_valid_point_plateau"
    dialog = SimpleOptimizerReportDialog()
    try:
        dialog.set_result(result)
        for output in (render_stage2_markdown(result), render_stage2_html(result),
                       dialog._interpretation.text()):
            assert "暫定" not in output
            assert "推奨" in output
    finally:
        dialog.close()
