"""GUI tests for position and spatial-processing comparisons on generated images."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace
import unicodedata

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
import numpy as np
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTabWidget,
)

from src.gui.app_window import _Stage3KnownTruthWorker
from src.gui.ui_profile import UiProfile
from src.gui.stage3_report_dialog import (
    Stage3ReportPathTooLongError,
    Stage3ReportDialog,
    _HorizontalBarChart,
    _postprocess_stratum_rows,
    render_stage3_html,
    render_stage3_markdown,
    write_stage3_result_bundle,
)
from src.i18n import get_language, set_language


@pytest.fixture(autouse=True)
def _stage3_gui_uses_research_profile(request):
    """Select the research profile for comparison controls."""

    if "main_window" in request.fixturenames:
        window = request.getfixturevalue("main_window")
        window._apply_ui_profile_from_shell(UiProfile.RESEARCH)


class _DisplayResult:
    technical_complete = True
    development_usable = True
    development_only = True
    final_qualification = False
    apply_authorized = False
    holdout_opened = False
    core_shortlist_ids = ("core-a",)
    postprocess_shortlist_ids = ("post-a",)

    def to_public_dict(self):
        pair_contract = (
            ("translation_subpixel", "translation", (0.17, -0.13),
             (0.0, 0.0), (1.0, 1.0), 0.0),
            ("translation_observed", "translation", (1.2, -0.84),
             (0.0, 0.0), (1.0, 1.0), 0.0),
            ("sinusoidal_short", "sinusoidal", (0.23, -0.19),
             (0.15, 0.12), (22.0, 22.0), 0.0),
            ("sinusoidal_medium", "sinusoidal", (0.23, -0.19),
             (0.15, 0.12), (44.0, 44.0), 0.0),
            ("sinusoidal_long", "sinusoidal", (0.23, -0.19),
             (0.15, 0.12), (66.0, 66.0), 0.0),
            ("local_sharp", "local", (0.0, 0.0),
             (0.0, 0.0), (1.0, 1.0), 11.0),
            ("local_medium", "local", (0.0, 0.0),
             (0.0, 0.0), (1.0, 1.0), 22.0),
            ("local_broad", "local", (0.0, 0.0),
             (0.0, 0.0), (1.0, 1.0), 33.0),
        )
        cases = []
        for pair_index, (pair_id, kind, shift, amplitude, period, radius) in enumerate(
                pair_contract):
            for replica in range(4):
                cases.append({
                    "case_id": (
                        f"{pair_id}_clean" if replica == 0
                        else f"{pair_id}_noisy_r{replica:02d}"),
                    "truth_pair_id": pair_id,
                    "kind": kind,
                    "noise_variant": replica > 0,
                    "noise_replica_index": replica,
                    "noise_sigma": 1.25 if replica else 0.0,
                    # Current contract: every noisy case has its own seed.
                    "noise_seed": (
                        100 * (pair_index + 1) + replica if replica else 0),
                    "shift_xy_px": list(shift),
                    "amplitude_xy_px": list(amplitude),
                    "period_xy_px": list(period),
                    "local_radius_px": radius,
                    "local_peak_strain": 0.005 if kind == "local" else 0.0,
                })
        modes = ("parabola", "gaussian", "icgn_bspline3", "icgn_bspline5")
        guard_ids = (
            "translation_subpixel_clean",
            "sinusoidal_short_clean",
            "sinusoidal_short_noisy_r01",
            "local_sharp_noisy_r01",
        )
        post_grid = [
            [f"post_{smoothing}_{window}_{regularization}",
             smoothing, window, regularization]
            for smoothing in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
            for window in (1, 3, 5, 7)
            for regularization in (0.0, 5.0, 10.0, 20.0, 40.0)
        ]
        core_rows = []
        guard_details = []
        for index, mode in enumerate(modes):
            method = "icgn" if mode.startswith("icgn_") else mode
            interpolation = mode.removeprefix("icgn_") if method == "icgn" else ""
            core_rows.append({
                "candidate_id": f"s7_{mode}",
                "subset_size_px": 7,
                "subpixel_method": method,
                "icgn_interp": interpolation,
                "displacement_rmse_px": 0.020 + 0.002 * index,
                "displacement_risk": 0.040 + 0.002 * index,
                "strain_rmse": 0.0010 + 0.0001 * index,
                "strain_risk": 0.050 + 0.002 * index,
                "failure_fraction": 0.01,
                "total_count": 400,
                "lost_count": 4,
                "case_count": 4,
                "failed_case_count": 0,
                "short_wave_recovery": 1.0,
                "elapsed_seconds": 1.0 + index,
            })
            for case_index, case_id in enumerate(guard_ids):
                guard_details.append({
                    "candidate_id": f"s7_{mode}",
                    "case_id": case_id,
                    "subset_size_px": 7,
                    "subpixel_method": method,
                    "icgn_interp": interpolation,
                    "total_count": 100,
                    "lost_count": 1,
                    "failure_fraction": 0.01,
                    "displacement_rmse_px": 0.020 + 0.002 * index + 0.001 * case_index,
                    "displacement_risk": 0.040 + 0.002 * index + 0.001 * case_index,
                    "strain_rmse": 0.001,
                    "strain_risk": 0.05,
                    "short_wave_recovery": 0.95,
                    "elapsed_seconds": 0.25,
                    "execution_failed": False,
                })
        post_rows = []
        for candidate_id, smoothing, window, regularization, balance in (
            ("post-a", 0.5, 3, 10.0, 0.050),
            ("post-b", 1.0, 5, 20.0, 0.055),
        ):
            post_rows.append({
                "candidate_id": candidate_id,
                "core_candidate_id": "s7_icgn_bspline5",
                "postprocess_id": candidate_id,
                "smoothing_sigma_grid": smoothing,
                "strain_window": window,
                "displacement_regularization": regularization,
                "failure_fraction": 0.01,
                "displacement_rmse_px": 0.024,
                "displacement_risk": 0.06,
                "strain_rmse": 0.0011,
                "strain_risk": 0.08,
                "balanced_displacement_risk": balance + 0.01,
                "balanced_strain_risk": balance,
                "balanced_failure_fraction": 0.01,
                "worst_stratum_strain_risk": balance + 0.03,
                "short_wave_recovery": 0.93,
                "virtual_gauge_length_px": 13.0,
                "regularization_length_px": 4.0,
                "failed_case_count": 0,
                "total_count": 3200,
                "lost_count": 32,
            })
        strata = []
        for pair_index, (pair_id, *_rest) in enumerate(pair_contract):
            for noisy in (False, True):
                for candidate_id, smoothing, window, regularization in (
                    ("post-a", 0.5, 3, 10.0),
                    ("post-b", 1.0, 5, 20.0),
                ):
                    post_a_wins = (pair_index + int(noisy)) % 2 == 0
                    winner = candidate_id == ("post-a" if post_a_wins else "post-b")
                    strata.append({
                        "candidate_id": candidate_id,
                        "core_candidate_id": "s7_icgn_bspline5",
                        "postprocess_id": candidate_id,
                        "truth_pair_id": pair_id,
                        "noise_variant": noisy,
                        "smoothing_sigma_grid": smoothing,
                        "strain_window": window,
                        "displacement_regularization": regularization,
                        "case_count": 3 if noisy else 1,
                        "total_count": 300 if noisy else 100,
                        "lost_count": 3 if noisy else 1,
                        "failure_fraction": 0.01,
                        "displacement_rmse_px": 0.024,
                        "displacement_risk": 0.06 if winner else 0.07,
                        "strain_rmse": 0.0011,
                        "strain_risk": 0.05 if winner else 0.08,
                        "short_wave_recovery": 0.93,
                        "failed_case_count": 0,
                    })
        return {
            "schema": "shinari/product-stage3-known-truth-result/3",
            "status": "development_complete",
            "technical_complete": True,
            "development_usable": True,
            "development_only": True,
            "final_qualification": False,
            "apply_authorized": False,
            "holdout_opened": False,
            "source_path": "C:/fixture/input.tif",
            "protocol_sha256": "p" * 64,
            "case_count": 32,
            "comparison_summary_ja": (
                "この結果は開発用の候補絞り込みであり、"
                "最終採用や適用許可ではありません。"
            ),
            "selected_primary_mode": "icgn_bspline5",
            "primary_selection_reason": "preferred_within_tolerance",
            "subpixel_guard_consistent": True,
            "warnings": ["ranking_reversal_observed"],
            "protocol": {
                "protocol_sha256": "p" * 64,
                "schema": "shinari/product-stage3-known-truth-protocol/3",
                "calculation_contract_version": (
                    "stage3a-product-known-truth-v4-independent-noise-2026-10-30"),
                "reference_shape": [112, 112],
                "source_roi_xywh": [8, 8, 96, 96],
                "patch_roi_xywh": [8, 8, 96, 96],
                "provisional_subset_size_px": 7,
                "search_range_px": 8,
                "comparison_step_size_px": 2,
                "core_candidates": [
                    {"candidate_id": "subset_7", "subset_size_px": 7},
                ],
                "subpixel_modes": list(modes),
                "preferred_primary_mode": "icgn_bspline5",
                "primary_selection_rule": {
                    "preferred_mode": "icgn_bspline5",
                    "material_difference_tolerance": 0.01,
                },
                "guard_case_ids": list(guard_ids),
                "guard_run_inventory": [
                    {"candidate_id": f"s7_{mode}", "subset_size_px": 7,
                     "subpixel_mode": mode, "case_id": case_id}
                    for mode in modes for case_id in guard_ids
                ],
                "primary_completion_case_ids": [
                    case["case_id"] for case in cases
                    if case["case_id"] not in guard_ids
                ],
                "case_specs": cases,
                "postprocess_grid": post_grid,
                "expected_scoring_point_counts": [
                    [7, case["case_id"], 100] for case in cases
                ],
                "estimated_dic_run_count": 44,
                "estimated_postprocess_evaluation_count": 3840,
            },
            "core_shortlist_ids": ["s7_icgn_bspline5"],
            "postprocess_shortlist_ids": ["post-a"],
            "core_evaluations": core_rows,
            "primary_full_evaluation": {
                "candidate_id": "s7_icgn_bspline5",
                "subset_size_px": 7,
                "subpixel_method": "icgn",
                "icgn_interp": "bspline5",
                "displacement_rmse_px": 0.025,
                "displacement_risk": 0.05,
                "strain_rmse": 0.0012,
                "strain_risk": 0.06,
                "failure_fraction": 0.01,
                "total_count": 3200,
                "lost_count": 32,
                "case_count": 32,
                "failed_case_count": 0,
                "short_wave_recovery": 0.92,
                "elapsed_seconds": 8.0,
            },
            "postprocess_evaluations": post_rows,
            "postprocess_strata": strata,
            "case_evaluations": guard_details,
        }

    def to_json(self, *, indent=2):
        return json.dumps(
            self.to_public_dict(), ensure_ascii=False, sort_keys=True,
            indent=indent,
        ) + "\n"


def test_user_selected_evaluated_subset_is_used_for_the_next_comparison(
    main_window,
    monkeypatch,
):
    """The next comparison uses the evaluated subset the user chose, not the recommended one."""

    main_window._popt_stage2_result = SimpleNamespace(
        selected_subset_size_px=7,
        candidates=(
            SimpleNamespace(subset_size_px=7),
            SimpleNamespace(subset_size_px=11),
        ),
    )
    started = []
    monkeypatch.setattr(
        main_window,
        "_toggle_stage3_known_truth",
        lambda: started.append(main_window._stage3_subset_choice_px),
    )

    main_window._start_stage3_from_subset(11)

    assert main_window._stage3_subset_choice_px == 11
    assert started == [11]


def test_stage3_report_is_graph_first_plain_and_has_no_apply_action(app):
    result = _DisplayResult()
    dialog = Stage3ReportDialog()
    dialog.set_result(result)
    dialog.resize(820, 620)
    dialog.show()
    app.processEvents()

    markdown = render_stage3_markdown(result)
    html = render_stage3_html(result)
    visible_text = [dialog.windowTitle()]
    visible_text.extend(label.text() for label in dialog.findChildren(QLabel))
    for tabs in dialog.findChildren(QTabWidget):
        visible_text.extend(tabs.tabText(index) for index in range(tabs.count()))
    combined = markdown + html + "\n".join(visible_text)
    assert "位置・空間処理の比較" in markdown
    assert "真値が既知の生成画像" in combined
    assert "正解が分かる生成画像" not in combined
    assert "補間方法" in markdown
    assert "IC-GN 補間" in markdown
    assert "変位平滑 σ [グリッド間隔]" in markdown
    assert "変位平滑 σ [グリッド間隔]" in html
    assert "ひずみ計算窓 N×N" in markdown
    assert "90%保持波長 [px]" in markdown
    assert "二乗平均平方根誤差（RMSE）" in markdown
    assert "ノイズ低減と細かな変形の減衰を見比べて選べます" in markdown
    assert "ノイズ低減となまり" not in markdown
    assert "デジタル画像相関（DIC）" in markdown
    assert "変位RMSE [px]" in markdown
    assert "ひずみの正規化真値誤差 [0–1]" in markdown
    assert "DIC解析失敗点は最大誤差1として含めます" in markdown
    overall = (
        "全体値は、ひずみの真値がある6種類の変形"
        "（短波長・中波長・長波長と局所3種）を同じ重みで平均した値です"
    )
    assert overall in markdown
    assert overall in html
    assert "短波長変位の振幅再現率 [%]" in markdown
    assert "DIC解析失敗率 [%]" in markdown
    for forbidden in (
        "工程2", "工程3", "前半", "後半", "STAGE",
        "条件内", "対象外", "risk", "リスク",
        "正解との差", "短い変形の残り", "解析できなかった点",
    ):
        assert forbidden not in combined

    labels = tuple(button.text() for button in dialog.findChildren(QPushButton))
    assert all("反映" not in label and "Apply" not in label for label in labels)
    assert dialog.windowTitle() == "位置・空間処理の比較"
    assert "補間方法 = IC-GN" in dialog._recommendation.text()
    assert "IC-GN 補間 = bspline5" in dialog._recommendation.text()
    assert "IC-GNは逆合成ガウス・ニュートン法です。" in markdown
    assert "IC-GNは逆合成ガウス・ニュートン法です。" in html
    assert (
        "IC-GNは逆合成ガウス・ニュートン法です。"
        in dialog._recommendation.toolTip()
    )
    assert dialog._spatial_tabs.tabToolTip(0) == "単位: グリッド間隔"
    for charts in dialog._spatial_charts.values():
        assert "全体値は、ひずみの真値がある6種類の変形" in charts["error"].toolTip()
    assert (
        "全体値は"
        not in dialog._spatial_charts["strain_window"]["recovery"].toolTip()
    )
    assert dialog.size().width() == 820
    assert dialog.size().height() == 620
    assert len(dialog._position_charts["error"].points) == 4
    assert [dialog._tabs.tabText(index) for index in range(dialog._tabs.count())] == [
        "補間方法", "空間処理", "真値の条件",
    ]
    assert all(
        dialog._tabs.tabText(index) != "見方"
        for index in range(dialog._tabs.count())
    )
    for tabs in dialog._spatial_metric_tabs.values():
        assert [tabs.tabText(index) for index in range(tabs.count())] == [
            "真値誤差", "短波長応答",
        ]
    for area in dialog.findChildren(QAbstractScrollArea):
        assert area.horizontalScrollBar().maximum() == 0
    for line in markdown.splitlines():
        if line.startswith("|") and line.endswith("|"):
            assert len(line.strip("|").split("|")) <= 4

    assert html.count("<svg") == 9
    assert html.count('class="axis-line"') == 9
    assert html.count('class="axis-label"') == 9
    assert "<table" not in html
    assert '<h2 id="truth">真値の条件</h2>' in html
    assert "## 真値の条件" in markdown
    assert "overflow-x" not in html
    assert '<meta name="viewport"' in html
    assert ".pair{display:grid;grid-template-columns:1fr" in html
    assert "@media print" in html
    assert ".axis-line,.axis-tick{stroke:#000}" in html
    assert dialog._position_charts["error"].minimum_text_point_size >= 9.0
    assert dialog._position_charts["error"].axis_maximum() == pytest.approx(0.05)
    assert dialog._position_charts["failure"].percent is True
    assert dialog._position_charts["recovery"].axis_maximum() >= 100.0
    assert all(
        charts["error"].axis_maximum() == 1.0
        for charts in dialog._spatial_charts.values()
    )
    assert ">0.025</text>" in html and ">0.05</text>" in html
    assert ">0%</text>" in html and ">50%</text>" in html
    assert ">100%</text>" in html
    assert ">0.5</text>" in html and ">1</text>" in html


def test_english_title_names_both_parts_of_the_comparison(app):
    previous = get_language()
    try:
        set_language("en")
        dialog = Stage3ReportDialog()
        assert dialog.windowTitle() == "Subpixel and spatial processing comparison"
        assert dialog._title.text() == dialog.windowTitle()
        dialog.close()
    finally:
        set_language(previous)


def test_saved_reports_follow_english_language_without_japanese_text():
    previous = get_language()
    try:
        set_language("en")
        markdown = render_stage3_markdown(_DisplayResult())
        html = render_stage3_html(_DisplayResult())

        assert '<html lang="en">' in html
        assert not re.search(r"[ぁ-んァ-ヶ一-龯]", markdown)
        assert not re.search(r"[ぁ-んァ-ヶ一-龯]", html)
    finally:
        set_language(previous)


def test_completed_but_unusable_result_has_no_recommendation(app):
    payload = _DisplayResult().to_public_dict()
    payload["development_usable"] = False
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    assert "使用不可" in dialog._badge.text()
    assert "今回の推奨はありません" in dialog._recommendation.text()
    assert "設定選びには使えません" in render_stage3_markdown(payload)


def test_no_eligible_position_method_leaves_spatial_graphs_empty(app):
    payload = _DisplayResult().to_public_dict()
    payload.update({
        "development_usable": False,
        "selected_primary_mode": "",
        "primary_selection_reason": "no_eligible_mode",
        "primary_full_evaluation": None,
        "postprocess_evaluations": [],
        "postprocess_strata": [],
    })
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    assert len(dialog._position_charts["error"].points) == 4
    assert "今回の推奨はありません" in dialog._recommendation.text()
    assert all(
        not charts["error"].points and not charts["recovery"].points
        for charts in dialog._spatial_charts.values()
    )


def test_fallback_primary_selection_uses_gui_setting_names(app):
    payload = _DisplayResult().to_public_dict()
    payload.update({
        "selected_primary_mode": "gaussian",
        "primary_selection_reason": "minimum_regret_fallback",
    })
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)
    markdown = render_stage3_markdown(payload)

    assert "今回の推奨: 補間方法 = ガウス" in markdown
    assert "計14比較" not in markdown
    assert "補間方法 = ガウス" in dialog._recommendation.text()


def test_recovery_ratio_above_one_stays_a_percent_in_spatial_graph(app):
    payload = _DisplayResult().to_public_dict()
    payload["postprocess_evaluations"][0]["short_wave_recovery"] = 1.5
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    point = dialog._spatial_charts[
        "smoothing_sigma_grid"]["recovery"].points[0]
    assert point["recovery_percent"] == pytest.approx(150.0)
    markdown = render_stage3_markdown(payload)
    assert "短波長変位の振幅再現率 [%]" in markdown
    assert "150" in markdown


def test_percent_chart_does_not_append_percent_to_a_missing_value(app):
    chart = _HorizontalBarChart(
        "", "value", axis_label="", percent=True, digits=1)
    previous = get_language()
    try:
        set_language("ja")
        assert chart._value_text(None) == "値なし"
        set_language("en")
        assert chart._value_text(np.nan) == "No value"
    finally:
        set_language(previous)
        chart.close()


def test_spatial_graph_shows_clean_and_noisy_strain_error_side_by_side(app):
    payload = _DisplayResult().to_public_dict()
    for row in payload["postprocess_strata"]:
        row["strain_risk"] = 0.60 if row["noise_variant"] else 0.20

    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    points = dialog._spatial_charts["smoothing_sigma_grid"]["error"].points
    assert points
    assert all(point["clean_strain_risk"] == pytest.approx(0.20) for point in points)
    assert all(point["noisy_strain_risk"] == pytest.approx(0.60) for point in points)
    markdown = render_stage3_markdown(payload)
    html = render_stage3_html(payload)
    assert "ひずみの正規化真値誤差（全体値）：ノイズなし [0–1]" in markdown
    assert "ひずみの正規化真値誤差（全体値）：ノイズあり [0–1]" in markdown
    assert "ノイズなし" in html and "ノイズあり" in html
    assert "短波長変位の振幅再現率 [%]" in markdown


def test_noise_condition_description_validates_sigma_and_three_seeds(app):
    payload = _DisplayResult().to_public_dict()
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    description = dialog._noise_description
    assert description == (
        "ノイズあり＝参照画像と変形画像の両方へ、標準偏差1.25（輝度値の単位）の独立なガウスノイズを加えた3試行の平均です。\nノイズなしは追加ノイズなしの条件です。実画像のノイズ特性を測った値ではありません。"
    )
    assert description.count("\n") == 1
    assert dialog._spatial_tabs.toolTip() == description
    assert all(
        description in charts["error"].toolTip()
        for charts in dialog._spatial_charts.values()
    )
    assert description in render_stage3_markdown(payload)
    html = render_stage3_html(payload)
    assert "標準偏差1.25（輝度値の単位）" in html
    assert "実画像のノイズ特性を測った値ではありません" in html

    # Results of the old contracts added noise to the deformed image only and
    # reused seeds 1-3 for every truth pair; they stay readable and say so.
    old_payload = _DisplayResult().to_public_dict()
    old_payload["protocol"]["calculation_contract_version"] = (
        "stage3a-product-known-truth-v3-finite-footprint-2026-09-27")
    for case in old_payload["protocol"]["case_specs"]:
        case["noise_seed"] = case["noise_replica_index"]
    old_dialog = Stage3ReportDialog()
    old_dialog.set_result(old_payload)
    assert old_dialog._noise_description == (
        "ノイズあり＝変形画像だけへ標準偏差1.25（輝度値の単位）のガウスノイズを加えた旧方式の3試行の平均です。\n"
        "参照画像のノイズが両画像で共通になるため、ノイズの影響を小さく見積もります。"
    )

    for mismatch in ("sigma", "seed", "shared_seed", "contract"):
        invalid_payload = _DisplayResult().to_public_dict()
        noisy_specs = [
            case for case in invalid_payload["protocol"]["case_specs"]
            if case["noise_variant"] is True
        ]
        if mismatch == "sigma":
            noisy_specs[0]["noise_sigma"] = 1.5
        elif mismatch == "seed":
            noisy_specs[1]["noise_seed"] = noisy_specs[0]["noise_seed"]
        elif mismatch == "shared_seed":
            # The current contract never reuses a seed in another truth pair.
            noisy_specs[3]["noise_seed"] = noisy_specs[0]["noise_seed"]
        else:
            invalid_payload["protocol"]["calculation_contract_version"] = "unknown"
        invalid_dialog = Stage3ReportDialog()
        invalid_dialog.set_result(invalid_payload)
        invalid_description = invalid_dialog._noise_description
        assert invalid_description == (
            "合成ノイズの強度・試行数を確認できません。\nノイズなしは追加ノイズなしの条件です。実画像のノイズ特性を測った値ではありません。"
        )
        assert "標準偏差" not in invalid_description
        assert "3試行" not in invalid_description
        assert invalid_description in render_stage3_markdown(invalid_payload)


@pytest.mark.parametrize("step,setting", [(4, "77.1 px"), (None, "あり / λ=10")])
def test_regularization_report_uses_recorded_grid_spacing_in_all_outputs(app, step, setting):
    payload = _DisplayResult().to_public_dict()
    if step is None:
        payload["protocol"].pop("comparison_step_size_px", None)
    else:
        payload["protocol"]["comparison_step_size_px"] = step
    dialog = Stage3ReportDialog()
    try:
        dialog.set_result(payload)
        chart = dialog._spatial_charts["displacement_regularization"]["recovery"]
        assert setting in [point["label"] for point in chart.points]
        for report in (render_stage3_html(payload), render_stage3_markdown(payload)):
            assert setting in report
    finally:
        dialog.close()


def test_strain_window_graph_uses_short_wave_strain_truth_error(app):
    payload = _DisplayResult().to_public_dict()
    post_b = payload["postprocess_evaluations"][1]
    post_b["smoothing_sigma_grid"] = 0.5
    post_b["displacement_regularization"] = 10.0
    expected = {
        ("post-a", False): 0.25,
        ("post-a", True): 0.34,
        ("post-b", False): 0.47,
        ("post-b", True): 0.48,
    }
    for row in payload["postprocess_strata"]:
        if row["postprocess_id"] == "post-b":
            row["smoothing_sigma_grid"] = 0.5
            row["displacement_regularization"] = 10.0
        if row["truth_pair_id"] == "sinusoidal_short":
            row["strain_risk"] = expected[
                (row["postprocess_id"], row["noise_variant"])
            ]

    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    chart = dialog._spatial_charts["strain_window"]["recovery"]
    assert chart.clean_key == "short_clean_strain_risk"
    assert chart.noisy_key == "short_noisy_strain_risk"
    points = {point["label"]: point for point in chart.points}
    assert points["3×3"]["short_clean_strain_risk"] == pytest.approx(0.25)
    assert points["3×3"]["short_noisy_strain_risk"] == pytest.approx(0.34)
    assert points["5×5"]["short_clean_strain_risk"] == pytest.approx(0.47)
    assert points["5×5"]["short_noisy_strain_risk"] == pytest.approx(0.48)
    assert "短波長ひずみの正規化真値誤差" in chart.title
    assert "小さいほど良い" in chart.title

    markdown = render_stage3_markdown(payload)
    html = render_stage3_html(payload)
    assert "短波長ひずみの正規化真値誤差：ノイズなし／あり [0–1]" in markdown
    assert "0.25 / 0.34" in markdown
    assert "0.47 / 0.48" in markdown
    assert "短波長ひずみの正規化真値誤差 [0–1]（小さいほど良い）" in html


def test_short_wave_description_uses_protocol_formula_and_graph_tooltips(app):
    payload = _DisplayResult().to_public_dict()
    payload["protocol"]["provisional_subset_size_px"] = 9
    payload["protocol"]["comparison_step_size_px"] = 4
    for case in payload["protocol"]["case_specs"]:
        if case["truth_pair_id"] == "sinusoidal_short":
            case["period_xy_px"] = [34.0, 34.0]

    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    visible_description = dialog._short_wave_note.text()
    description = dialog._short_wave_note.toolTip()
    assert visible_description.count("\n") == 1
    assert "短波長 λ = 34 px" in visible_description
    assert "比較領域（サブセット）9 px" in visible_description
    assert "実寸の記録なし" in visible_description
    assert "2×(サブセット 9 + 2×比較用グリッド間隔 4) = 34 px" in description
    assert "100%に近いほど、検査波長で与えた変位の振幅" in description
    assert "実画像から測った波長ではありません" in description
    assert "比較用に定めた波長" in description
    assert description in dialog._position_charts["recovery"].toolTip()
    for field in ("smoothing_sigma_grid", "displacement_regularization"):
        assert description in dialog._spatial_charts[field]["recovery"].toolTip()
    strain_window_tooltip = dialog._spatial_charts[
        "strain_window"]["recovery"].toolTip()
    assert description in strain_window_tooltip
    assert dialog._noise_description in strain_window_tooltip
    assert "34 px" in render_stage3_markdown(payload)
    assert "34 px" in render_stage3_html(payload)


def test_short_wave_description_fails_closed_on_protocol_mismatch(app):
    payload = _DisplayResult().to_public_dict()
    short_clean = next(
        case for case in payload["protocol"]["case_specs"]
        if case["truth_pair_id"] == "sinusoidal_short"
        and case["noise_variant"] is False
    )
    short_clean["period_xy_px"] = [23.0, 22.0]

    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    description = dialog._short_wave_note.toolTip()
    assert description == (
        "短波長の生成条件を確認できません。\n"
        "完全な結果JSONを開き直してください。"
    )
    assert dialog._short_wave_note.text() == "短波長の生成条件を確認できません。"
    assert "検査波長:" not in description
    assert description in dialog._position_charts["recovery"].toolTip()
    assert description in render_stage3_markdown(payload)
    assert "完全な結果JSONを開き直してください。" in render_stage3_html(payload)


def _scaled_payload(scale=0.025):
    """The fixture with the subset of the design example, S=21 at 0.025 mm/px."""

    payload = _DisplayResult().to_public_dict()
    protocol = payload["protocol"]
    protocol["pixel_scale_mm_per_px"] = scale
    protocol["provisional_subset_size_px"] = 21
    protocol["comparison_step_size_px"] = 4
    protocol["patch_roi_xywh"] = protocol["source_roi_xywh"] = [0, 0, 256, 256]
    gauge = 29.0
    multiples = {
        "sinusoidal_short": 2.0, "sinusoidal_medium": 4.0, "sinusoidal_long": 6.0,
        "local_sharp": 1.0, "local_medium": 2.0, "local_broad": 3.0,
    }
    for case in protocol["case_specs"]:
        multiple = multiples.get(case["truth_pair_id"])
        if case["kind"] == "sinusoidal":
            case["period_xy_px"] = [multiple * gauge] * 2
        elif case["kind"] == "local":
            case["local_radius_px"] = multiple * gauge
    return payload


def test_result_screen_states_the_truth_and_its_real_size(app):
    payload = _scaled_payload()
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    first, second = dialog._short_wave_note.text().split("\n")
    assert first == (
        "短波長 λ = 58 px（1.45 mm）｜比較領域（サブセット）21 px（0.525 mm）"
        "｜スケール 0.025 mm/px"
    )
    assert second == (
        "短波長の真値: u = 0.23 + 0.15 sin(2πx/λ) cos(2πy/λ) px、"
        "v = \u22120.19 + 0.12 cos(2πx/λ) sin(2πy/λ) px"
    )
    table = dialog._truth_table
    rows = [
        [table.item(row, column).text() for column in range(table.columnCount())]
        for row in range(table.rowCount())
    ]
    assert table.columnCount() == 4 and len(rows) == 8
    assert rows[0] == [
        "短波長",
        "λ 58 px（1.45 mm）、振幅 0.15／0.12 px（0.00375／0.003 mm）",
        "0.0208", rows[0][3],
    ]
    assert [row[2] for row in rows[:6]] == [
        "0.0208", "0.0104", "0.00694", "0.005", "0.005", "0.005"]
    assert float(rows[0][3]) == pytest.approx(0.0199, abs=5e-5)
    assert rows[1][1].startswith("λ 116 px（2.9 mm）")
    assert rows[2][1].startswith("λ 174 px（4.35 mm）")
    assert rows[3][:2] == ["局所（狭い）", "半径 r = 29 px（0.725 mm）"]
    assert rows[5][1] in ("半径 r = 87 px（2.17 mm）", "半径 r = 87 px（2.18 mm）")
    for row in rows[6:]:
        assert row[2] == "0"
        assert row[3] == "10⁻⁵（下限・全体値から除外）"
    note = dialog._truth_note.text()
    assert "失敗点は1として残します" in note
    assert "空間分解能を測った値ではありません" in note
    markdown = render_stage3_markdown(payload)
    html = render_stage3_html(payload)
    for report in (markdown, html):
        assert "λ 58 px（1.45 mm）" in report
        assert "sin(2πx/λ) cos(2πy/λ)" in report
        assert "10⁻⁵（下限・全体値から除外）" in report
    assert "2×(サブセット 21 + 2×比較用グリッド間隔 4) = 58 px（1.45 mm）" in (
        dialog._short_wave_note.toolTip())


def test_result_without_a_recorded_scale_stays_in_pixels(app):
    payload = _scaled_payload()
    del payload["protocol"]["pixel_scale_mm_per_px"]
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    assert "実寸の記録なし" in dialog._short_wave_note.text()
    assert "mm" not in dialog._short_wave_note.text()
    table = dialog._truth_table
    assert table.rowCount() == 8
    assert not any(
        "mm" in table.item(row, 1).text() for row in range(table.rowCount()))


def test_result_screen_says_which_deformations_each_graph_uses(app):
    """The formula on top is the short wave's; most graphs aggregate other cases."""

    payload = _scaled_payload()
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    second = dialog._short_wave_note.text().split("\n")[1]
    assert second.startswith("短波長の真値: u = ")

    for name, heading in (
        ("error", "変位RMSE [px]"), ("failure", "DIC解析失敗率 [%]"),
    ):
        assert dialog._position_charts[name].title == (
            heading + "\n一様移動・短波長・局所で集計。小さいほど良い")
        for condition in (
            "一様移動（小数画素）のノイズなし",
            "短波長のノイズなし",
            "短波長のノイズあり1試行",
            "局所（狭い）のノイズあり1試行",
        ):
            assert condition in dialog._position_charts[name].toolTip()
    for charts in dialog._spatial_charts.values():
        assert charts["error"].title == (
            "ひずみの正規化真値誤差 [0–1]\n"
            "全体値＝波状と局所の平均。小さいほど良い"
        )
        assert charts["error"].axis_label == "ひずみの正規化真値誤差 [0–1]"
        # The headline stays short; the tooltip names the deformations.
        assert "短波長・中波長・長波長と局所3種" in charts["error"].toolTip()

    usage = dialog._truth_usage.text()
    assert len(usage.split("\n")) == 2
    assert "［真値誤差］の全体値＝短波長・中波長・長波長と局所3種の平均" in usage
    assert "［短波長応答］＝短波長だけ" in usage
    assert "［補間方法］の変位RMSEと失敗率" in usage
    assert "4条件" in usage

    local = dialog._local_truth.text()
    assert "\n" not in local
    assert "中心で εxx = 0.005 のガウス形" in local
    assert "u = 0.005 X G px" in local
    assert "v = −0.005 r G px" in local
    assert "G = exp(−(X²+Y²)/(2r²))" in local
    assert "5%以上の点だけを評価" in dialog._local_truth.toolTip()

    markdown = render_stage3_markdown(payload)
    html = render_stage3_html(payload)
    assert "全体値＝波状と局所の平均" in html
    assert "ひずみの正規化真値誤差（全体値）：ノイズなし [0–1]" in markdown
    assert "ひずみの正規化真値誤差（全体値）：ノイズあり [0–1]" in markdown
    assert "変位RMSE [px]：一様移動・短波長・局所で集計" in html
    assert "DIC解析失敗率 [%]：一様移動・短波長・局所で集計" in html
    for report in (markdown, html):
        assert "短波長の真値: u = " in report
        assert "局所（狭い）のノイズあり1試行" in report
        assert "このうち短波長の2条件の値です" in report
        assert "［短波長応答］＝短波長だけ" in report
        assert "中心で εxx = 0.005 のガウス形" in report
        assert "5%以上の点だけを評価" in report


def test_graph_headings_carry_no_counted_names(app):
    payload = _scaled_payload()
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    charts = [*dialog._position_charts.values()]
    for spatial in dialog._spatial_charts.values():
        charts.extend(spatial.values())
    html = render_stage3_html(payload)
    captions = re.findall(r"<figcaption>(.*?)</figcaption>", html)
    assert captions
    for heading in [chart.title for chart in charts] + captions:
        assert not re.search(r"\d(条件|種)", heading), heading


def test_the_two_recovery_graphs_say_how_each_is_aggregated(app):
    """One name, two aggregates: the difference shows without opening a tooltip."""

    payload = _scaled_payload()
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    heading = "短波長変位の振幅再現率 [%]\n"
    position = dialog._position_charts["recovery"]
    assert position.title == (
        heading + "ノイズなしとノイズありの一部の試行で集計。100%に近いほど良い")
    spatial_tabs = ("smoothing_sigma_grid", "displacement_regularization")
    for field in spatial_tabs:
        assert dialog._spatial_charts[field]["recovery"].title == (
            heading + "ノイズなしとノイズあり全試行を半々に平均。100%に近いほど良い")
    for chart in (
        position, *(dialog._spatial_charts[field]["recovery"] for field in spatial_tabs),
    ):
        tooltip = chart.toolTip()
        assert "ノイズなしとノイズあり1試行の2条件を、解析成功点の数で重み付けて" in tooltip
        assert "ノイズあり3試行をまとめた値を半々に平均" in tooltip
        assert "2つの値が一致するとは限りません" in tooltip
    html = render_stage3_html(payload)
    markdown = render_stage3_markdown(payload)
    assert "短波長変位の振幅再現率 [%]：ノイズなしとノイズありの一部の試行で集計" in html
    assert "短波長変位の振幅再現率 [%]：ノイズなしとノイズあり全試行を半々に平均" in html
    for report in (markdown, html):
        assert "ノイズあり3試行をまとめた値を半々に平均" in report


def test_position_recovery_scope_is_not_stated_when_the_protocol_disagrees(app):
    payload = _scaled_payload()
    payload["protocol"]["guard_case_ids"] = (
        payload["protocol"]["guard_case_ids"][:3])
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    chart = dialog._position_charts["recovery"]
    assert "集計した条件を確認できません" in chart.title
    assert "一部の試行" not in chart.title
    assert "［補間方法］の振幅再現率の集計条件を確認できません" in chart.toolTip()
    assert "1試行の2条件を" not in chart.toolTip()


def test_truth_table_defines_the_largest_true_strain(app):
    payload = _scaled_payload()
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    table = dialog._truth_table
    tooltip = table.horizontalHeaderItem(2).toolTip()
    assert "√(εxx²+εyy²+2εxy²)" in tooltip
    assert "中波長・長波長の真値は、短波長と同じ式で λ だけが違います" in tooltip
    assert all(
        table.item(row, 2).toolTip() == tooltip
        for row in range(table.rowCount()))
    for report in (render_stage3_markdown(payload), render_stage3_html(payload)):
        assert "√(εxx²+εyy²+2εxy²)" in report


def test_long_truth_heading_takes_a_second_line(app):
    """The fixed column keeps its width; the English heading is not cut."""

    from PySide6.QtCore import Qt

    previous = get_language()
    try:
        set_language("en")
        dialog = Stage3ReportDialog()
        header = dialog._truth_table.horizontalHeader()
        assert dialog._truth_table.horizontalHeaderItem(2).text() == (
            "Largest ground-truth strain")
        assert dialog._truth_table.columnWidth(2) == 120
        assert header.defaultAlignment() & Qt.TextWordWrap
        assert header.minimumHeight() >= 2 * header.fontMetrics().lineSpacing()
    finally:
        set_language(previous)


def test_stated_scopes_match_the_registered_calculation():
    """A change to these sets must update the wording on the screen."""

    from src.core.optimizer_stage3_known_truth import (
        GUARD_CASE_IDS,
        NOISY_REPLICA_COUNT,
    )
    from src.gui.stage3_report_dialog import _STRAIN_TRUTH_PAIR_IDS

    assert NOISY_REPLICA_COUNT == 3
    assert GUARD_CASE_IDS == (
        "translation_subpixel_clean",
        "sinusoidal_short_clean",
        "sinusoidal_short_noisy_r01",
        "local_sharp_noisy_r01",
    )
    assert _STRAIN_TRUTH_PAIR_IDS == (
        "sinusoidal_short", "sinusoidal_medium", "sinusoidal_long",
        "local_sharp", "local_medium", "local_broad",
    )


def test_position_scope_is_not_stated_when_the_protocol_disagrees(app):
    payload = _scaled_payload()
    payload["protocol"]["guard_case_ids"] = (
        payload["protocol"]["guard_case_ids"][:3])
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    for name in ("error", "failure"):
        chart = dialog._position_charts[name]
        assert "集計した条件を確認できません" in chart.title
        assert "4条件" not in chart.title + chart.toolTip()
    usage = dialog._truth_usage.text()
    assert "集計条件を確認できません" in usage and "4条件" not in usage
    assert "［真値誤差］の全体値" in usage
    for report in (render_stage3_markdown(payload), render_stage3_html(payload)):
        assert "4条件の評価点" not in report
        assert "集計した条件を確認できません" in report


def test_local_truth_is_not_stated_when_the_peaks_disagree(app):
    payload = _scaled_payload()
    for case in payload["protocol"]["case_specs"]:
        if case["truth_pair_id"] == "local_broad":
            case["local_peak_strain"] = 0.004
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    assert dialog._local_truth.isHidden()
    assert "ガウス形" not in render_stage3_markdown(payload)
    assert "ガウス形" not in render_stage3_html(payload)


def test_truth_explanations_go_with_an_empty_table(app):
    payload = _scaled_payload()
    payload["protocol"]["case_specs"] = [
        case for case in payload["protocol"]["case_specs"]
        if case["truth_pair_id"] != "translation_observed"
    ]
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    assert dialog._truth_table.rowCount() == 0
    assert dialog._truth_usage.isHidden() and dialog._local_truth.isHidden()
    markdown = render_stage3_markdown(payload)
    html = render_stage3_html(payload)
    assert "ガウス形" not in markdown and "ガウス形" not in html
    assert "［短波長応答］" not in markdown and "［短波長応答］" not in html


@pytest.mark.parametrize("language", ("ja", "en"))
def test_every_tab_fits_820_by_620_without_horizontal_scrolling(app, language):
    previous = get_language()
    try:
        set_language(language)
        dialog = Stage3ReportDialog()
        dialog.set_result(_scaled_payload())
        dialog.resize(820, 620)
        dialog.show()
        for index in range(dialog._tabs.count()):
            dialog._tabs.setCurrentIndex(index)
            app.processEvents()
            for area in dialog.findChildren(QAbstractScrollArea):
                assert area.horizontalScrollBar().maximum() == 0
        assert dialog.size().width() == 820 and dialog.size().height() == 620
        assert len(dialog._short_wave_note.text().split("\n")) == 2
        table = dialog._truth_table
        assert table.horizontalHeader().length() <= table.viewport().width()
        dialog._tabs.setCurrentIndex(dialog._tabs.indexOf(
            table.parentWidget()))
        app.processEvents()
        assert table.verticalScrollBar().maximum() == 0
        dialog.close()
    finally:
        set_language(previous)


@pytest.mark.parametrize("language", ("ja", "en"))
def test_truth_wording_stays_within_its_space(app, language):
    """Bound the text by width units: the offscreen font is not the real one.

    One unit is about 5.2 px in the 11 px labels and 6 px in the bold chart
    titles, so the limits hold at the 720 px minimum width.  Real-font drawing
    is a separate check when this screen changes.
    """

    def units(text):
        return sum(
            2 if unicodedata.east_asian_width(character) in "FW" else 1
            for character in text
        )

    previous = get_language()
    try:
        set_language(language)
        dialog = Stage3ReportDialog()
        dialog.set_result(_scaled_payload())
        usage = dialog._truth_usage.text().split("\n")
        assert len(usage) == 2
        assert all(units(line) <= 130 for line in usage)
        assert units(dialog._local_truth.text()) <= 260
        assert units(dialog._truth_note.text()) <= 260
        charts = [*dialog._position_charts.values()]
        for spatial in dialog._spatial_charts.values():
            charts.extend(spatial.values())
        for chart in charts:
            assert all(units(line) <= 106 for line in chart.title.split("\n"))
        dialog.close()
    finally:
        set_language(previous)


def test_truth_table_reports_the_problem_when_the_protocol_disagrees(app):
    payload = _scaled_payload()
    payload["protocol"]["case_specs"] = [
        case for case in payload["protocol"]["case_specs"]
        if case["truth_pair_id"] != "local_broad"
    ]
    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    assert dialog._truth_table.rowCount() == 0
    assert "真値の条件を確認できません" in dialog._truth_note.text()


def test_overall_value_leaves_out_the_translations_without_a_true_strain():
    from src.gui.stage3_report_dialog import _noise_split_strain_risk

    payload = _DisplayResult().to_public_dict()
    expected = {}
    for row in payload["postprocess_strata"]:
        pair_id = row["truth_pair_id"]
        if pair_id.startswith("translation_"):
            row["strain_risk"] = 1.0
        else:
            expected.setdefault((row["postprocess_id"], row["noise_variant"]), []).append(
                row["strain_risk"])

    split = _noise_split_strain_risk(payload)

    for post_id in ("post-a", "post-b"):
        clean, noisy = split[("s7_icgn_bspline5", post_id)]
        assert clean == pytest.approx(sum(expected[(post_id, False)]) / 6.0)
        assert noisy == pytest.approx(sum(expected[(post_id, True)]) / 6.0)


def test_noise_split_graph_fails_closed_when_one_registered_pair_is_missing(app):
    payload = _DisplayResult().to_public_dict()
    payload["postprocess_strata"].pop()

    dialog = Stage3ReportDialog()
    dialog.set_result(payload)

    for charts in dialog._spatial_charts.values():
        assert charts["error"].points
        assert all(
            point["clean_strain_risk"] is None
            and point["noisy_strain_risk"] is None
            for point in charts["error"].points
        )
    window_points = dialog._spatial_charts["strain_window"]["recovery"].points
    assert window_points
    assert all(
        point["short_clean_strain_risk"] is None
        and point["short_noisy_strain_risk"] is None
        for point in window_points
    )
    assert "ノイズ別の結果を確認できません" in render_stage3_html(payload)


def test_postprocess_strata_join_uses_stable_identity_with_suffix():
    payload = _DisplayResult().to_public_dict()
    for row in payload["postprocess_strata"]:
        row["candidate_id"] += "__generated_image__clean"
        row.pop("smoothing_sigma_grid", None)
        row.pop("strain_window", None)
        row.pop("displacement_regularization", None)

    joined = _postprocess_stratum_rows(payload)

    assert joined
    assert all(row.get("smoothing_sigma_grid") is not None for row in joined)
    assert all(row.get("strain_window") is not None for row in joined)
    assert all(row.get("displacement_regularization") is not None for row in joined)


def test_stage3_bundle_is_atomic_collision_safe_and_preserves_existing(
    tmp_path: Path,
    monkeypatch,
):
    result = _DisplayResult()
    first = write_stage3_result_bundle(result, tmp_path)
    second = write_stage3_result_bundle(result, tmp_path)
    assert first != second
    for bundle in (first, second):
        assert {path.name for path in bundle.iterdir()} == {
            "result.json", "protocol.json", "report.md", "report.html",
        }
        assert json.loads(
            (bundle / "protocol.json").read_text(encoding="utf-8")
        )["schema"] == "shinari/product-stage3-known-truth-protocol/3"
    snapshot = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*") if path.is_file()
    }

    from src.gui import simple_optimizer_report_dialog as stage2_report
    original = stage2_report._write_text_fsynced

    def fail_on_markdown(path, text):
        if Path(path).name == "report.md":
            raise OSError("injected write failure")
        return original(path, text)

    monkeypatch.setattr(stage2_report, "_write_text_fsynced", fail_on_markdown)
    with pytest.raises(OSError, match="injected"):
        write_stage3_result_bundle(result, tmp_path)

    assert {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*") if path.is_file()
    } == snapshot
    assert not tuple(tmp_path.glob(".tmp_*"))

    missing_protocol = _DisplayResult().to_public_dict()
    missing_protocol.pop("protocol")
    with pytest.raises(ValueError, match="complete protocol"):
        write_stage3_result_bundle(missing_protocol, tmp_path)
    assert not tuple(tmp_path.glob(".tmp_*"))


def test_stage3_bundle_truncates_long_source_name_for_windows_component_limit(
    tmp_path: Path,
):
    payload = _DisplayResult().to_public_dict()
    payload["source_path"] = "C:/fixture/" + "very_long_input_" * 20 + ".tif"

    bundle = write_stage3_result_bundle(payload, tmp_path)

    assert len(bundle.name) <= 140
    assert (bundle / "result.json").is_file()
    assert (bundle / "protocol.json").is_file()
    if os.name == "nt":
        assert all(_utf16_units(path) <= 259 for path in bundle.iterdir())


def _utf16_units(path: Path) -> int:
    return len(str(path).encode("utf-16-le", errors="surrogatepass")) // 2


def _parent_with_utf16_units(base: Path, target: int) -> Path:
    parent = base / "日本語 空白_\U0001f600_"
    padding = target - _utf16_units(parent)
    assert padding >= 0, "test TEMP must leave room for the requested boundary"
    return parent.with_name(parent.name + "p" * padding)


@pytest.mark.skipif(os.name != "nt", reason="ordinary Windows path boundary")
@pytest.mark.parametrize("parent_units", (128, 227))
def test_stage3_bundle_bounds_complete_windows_paths_and_preserves_content(
    tmp_path: Path, parent_units: int,
):
    if parent_units == 128:
        # Keep a parent of at least 128 UTF-16 units. The supplied temporary
        # path may already be longer, so this fixture must not shorten it.
        parent_units = max(parent_units, _utf16_units(tmp_path / "日本語 空白_\U0001f600_"))
    parent = _parent_with_utf16_units(tmp_path, parent_units)
    assert _utf16_units(parent) == parent_units
    assert len(str(parent)) < parent_units  # Non-BMP characters are two WCHARs.
    payload = _DisplayResult().to_public_dict()
    payload["source_path"] = "C:/fixture/" + "very_long_input_" * 20 + ".tif"

    bundle = write_stage3_result_bundle(payload, parent)

    assert {path.name for path in bundle.iterdir()} == {
        "result.json", "protocol.json", "report.md", "report.html",
    }
    assert max(_utf16_units(path) for path in bundle.iterdir()) <= 259
    if parent_units == 227:
        assert _utf16_units(bundle / "protocol.json") == 259
    assert json.loads((bundle / "result.json").read_text("utf-8")) == payload
    assert json.loads((bundle / "protocol.json").read_text("utf-8")) == payload["protocol"]
    assert (bundle / "report.md").read_text("utf-8") == render_stage3_markdown(payload)
    assert (bundle / "report.html").read_text("utf-8") == render_stage3_html(payload)
    assert not tuple(parent.glob(".tmp_*"))


@pytest.mark.skipif(os.name != "nt", reason="ordinary Windows path boundary")
def test_stage3_bundle_rejects_parent_without_minimum_room_before_creation(tmp_path: Path):
    parent = _parent_with_utf16_units(tmp_path, 228)
    assert not parent.exists()

    with pytest.raises(Stage3ReportPathTooLongError):
        write_stage3_result_bundle(_DisplayResult(), parent)

    assert not parent.exists()


@pytest.mark.skipif(os.name != "nt", reason="ordinary Windows path boundary")
def test_stage3_bundle_rebudgets_widening_collision_suffix_without_overwrite(
    tmp_path: Path, monkeypatch,
):
    from src.gui import stage3_report_dialog as report

    stamp = "20260908_120000"
    monkeypatch.setattr(report, "datetime", SimpleNamespace(
        now=lambda: SimpleNamespace(strftime=lambda _format: stamp)))
    parent = _parent_with_utf16_units(tmp_path, 222)
    parent.mkdir()
    # 259 - parent(222) - separator(1) - /protocol.json(14) = 22.
    existing = []
    for suffix in range(100):
        ending = "_" + stamp + (f"_{suffix:02d}" if suffix else "")
        candidate = parent / ("inputname"[:22 - len(ending)] + ending)
        candidate.mkdir()
        # Preserve empty directories too, not only existing nonempty bundles.
        existing.append(candidate)
    sentinel = existing[0] / "result.json"
    sentinel.write_text("existing result", encoding="utf-8")
    payload = _DisplayResult().to_public_dict()
    payload["source_path"] = "inputname"

    bundle = write_stage3_result_bundle(payload, parent)

    assert bundle.name == "in_" + stamp + "_100"
    assert _utf16_units(bundle / "protocol.json") == 259
    assert all(path.is_dir() for path in existing)
    assert sentinel.read_text("utf-8") == "existing result"
    assert all(not tuple(path.iterdir()) for path in existing[1:])
    assert json.loads((bundle / "result.json").read_text("utf-8")) == payload


@pytest.mark.skipif(os.name != "nt", reason="ordinary Windows path boundary")
def test_stage3_bundle_collision_without_suffix_room_preserves_existing(
    tmp_path: Path, monkeypatch,
):
    from src.gui import stage3_report_dialog as report

    monkeypatch.setattr(report, "datetime", SimpleNamespace(
        now=lambda: SimpleNamespace(strftime=lambda _format: "20260908_120000")))
    parent = _parent_with_utf16_units(tmp_path, 227)
    bundle = write_stage3_result_bundle(_DisplayResult(), parent)
    snapshot = {p.name: p.read_bytes() for p in bundle.iterdir()}

    with pytest.raises(Stage3ReportPathTooLongError):
        write_stage3_result_bundle(_DisplayResult(), parent)

    assert {p.name: p.read_bytes() for p in bundle.iterdir()} == snapshot
    assert tuple(parent.iterdir()) == (bundle,)


def test_stage3_bundle_staging_collision_and_rename_failure_preserve_existing(
    tmp_path: Path, monkeypatch,
):
    from src.gui import stage3_report_dialog as report

    occupied = tmp_path / ".tmp_existing"
    occupied.mkdir()
    sentinel = occupied / "keep.txt"
    sentinel.write_text("untouched", encoding="utf-8")
    monkeypatch.setattr(report.tempfile, "_get_candidate_names",
                        lambda: iter(("existing", "newstage")))

    def fail_rename(_source, _destination):
        raise OSError("injected rename failure")

    monkeypatch.setattr(report.os, "rename", fail_rename)
    with pytest.raises(OSError, match="injected rename failure"):
        write_stage3_result_bundle(_DisplayResult(), tmp_path)

    assert tuple(tmp_path.iterdir()) == (occupied,)
    assert sentinel.read_text("utf-8") == "untouched"


def test_stage3_bundle_rejects_redirecting_parent_without_touching_target(tmp_path: Path):
    target = tmp_path / "target"
    target.mkdir()
    sentinel = target / "keep.txt"
    sentinel.write_text("untouched", encoding="utf-8")
    link = tmp_path / "redirect"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)
    try:
        with pytest.raises(OSError, match="symbolic link or junction"):
            write_stage3_result_bundle(_DisplayResult(), link / "output")
        assert tuple(target.iterdir()) == (sentinel,)
        assert sentinel.read_text("utf-8") == "untouched"
    finally:
        if os.name == "nt":
            link.rmdir()  # Remove only the test junction, never its target.
        else:
            link.unlink()


@pytest.mark.parametrize("language", ("ja", "en"))
def test_stage3_path_failure_keeps_result_and_manual_save_with_clear_notice(
    main_window, tmp_path: Path, monkeypatch, language: str,
):
    from src.core import optimizer_stage3_known_truth as stage3
    from src.gui import stage3_report_dialog as report

    class StrictResult(_DisplayResult):
        status = "development_complete"

        @classmethod
        def from_json(cls, text):
            assert json.loads(text) == cls().to_public_dict()
            return cls()

    previous_language = get_language()
    set_language(language)
    dialog = Stage3ReportDialog()
    worker = object()
    try:
        monkeypatch.setattr(stage3, "Stage3KnownTruthResult", StrictResult)
        monkeypatch.setattr(main_window, "_stage3_worker", worker)
        monkeypatch.setattr(main_window, "_stage3_active_generation", 27)
        monkeypatch.setattr(main_window, "_stage3_scope_dirty", False)
        monkeypatch.setattr(main_window, "_stage3_cancel_requested", False)

        def refuse_path(*_args, **_kwargs):
            raise Stage3ReportPathTooLongError("internal diagnostic, not UI text")

        monkeypatch.setattr(report, "write_stage3_result_bundle", refuse_path)
        shown = []

        def show_result():
            dialog.set_result(main_window._stage3_result,
                              bundle_dir=main_window._stage3_bundle_dir)
            shown.append(True)

        monkeypatch.setattr(main_window, "_show_stage3_report", show_result)
        main_window._on_stage3_done(StrictResult(), tmp_path, worker, 27)

        assert type(main_window._stage3_result) is StrictResult
        assert main_window._stage3_bundle_dir is None
        assert main_window._stage3_btn_report.isEnabled()
        assert shown == [True]
        expected = (
            "保存先のフォルダー名の合計が長すぎて自動保存できません。\n"
            "結果画面から、デスクトップなどの短い場所へ保存してください。"
            if language == "ja" else
            "The combined folder names are too long for automatic saving.\n"
            "From the results screen, save to a location with a shorter path, such as the Desktop."
        )
        assert main_window.statusBar().currentMessage() == expected
        assert dialog._record.text() == (
            "自動保存されていません" if language == "ja" else "Not saved automatically"
        )
        assert dialog._record.toolTip() == (
            "自動保存されていません。保存ボタンから別の場所へ保存してください。"
            if language == "ja" else
            "Not saved automatically. Use the save buttons to save elsewhere."
        )
        for method, filename in ((dialog._save_json, "saved.json"),
                                 (dialog._save_html, "saved.html")):
            destination = tmp_path / filename
            monkeypatch.setattr(report.QFileDialog, "getSaveFileName",
                                lambda *_args, **_kwargs: (str(destination), ""))
            method()
            assert destination.is_file()
        assert json.loads((tmp_path / "saved.json").read_text("utf-8")) == (
            main_window._stage3_result.to_public_dict())
        dialog.set_result(main_window._stage3_result, historical=True)
        assert dialog._record.text() == ""
    finally:
        # Done delivers data; finished separately releases worker ownership.
        if main_window._stage3_worker is worker:
            main_window._on_stage3_finished(worker, 27)
        dialog.close()
        set_language(previous_language)


@pytest.mark.parametrize(
    "payload",
    (
        {"protocol_sha256": "damaged"},
        {"core_evaluations": []},
        {"schema": "shinari/optimizer-stage3-known-truth-result/999"},
        {"apply_authorized": False},
    ),
)
def test_sparse_or_unknown_stage3_json_is_routed_to_strict_loader(
    app,
    main_window,
    monkeypatch,
    tmp_path: Path,
    payload,
):
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent

    target = tmp_path / "stage3.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    assert main_window._is_stage3_result_json_path(target)
    routed = []
    monkeypatch.setattr(
        main_window,
        "_load_stage3_result_path",
        lambda path: routed.append(Path(path)),
    )
    monkeypatch.setattr(
        main_window,
        "_load_preset_path",
        lambda _path: pytest.fail(
            "a Stage-3-only signature must never enter preset loading"),
    )
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(target))])
    event = QDropEvent(
        QPointF(10.0, 10.0),
        Qt.CopyAction,
        mime,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    main_window.dropEvent(event)
    app.processEvents()
    assert routed == [target]


def test_oversized_stage3_json_is_never_treated_as_a_preset(
    app,
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent

    target = tmp_path / "oversized_stage3.json"
    target.write_text(
        json.dumps({
            "schema": "shinari/optimizer-stage3-known-truth-result/1",
            "padding": "x" * (16 * 1024 * 1024),
        }),
        encoding="utf-8",
    )
    assert main_window._is_stage3_result_json_path(target)
    routed = []
    monkeypatch.setattr(
        main_window,
        "_load_stage3_result_path",
        lambda path: routed.append(Path(path)),
    )
    monkeypatch.setattr(
        main_window,
        "_load_preset_path",
        lambda _path: pytest.fail(
            "oversized Stage 3 JSON must never enter preset loading"),
    )
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(target))])
    event = QDropEvent(
        QPointF(10.0, 10.0),
        Qt.CopyAction,
        mime,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    main_window.dropEvent(event)
    app.processEvents()
    assert routed == [target]


def test_obsolete_stage3_v2_is_rejected_without_changing_current_state(
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    target = tmp_path / "obsolete_stage3_v2.json"
    target.write_text(
        json.dumps({
            "schema": "shinari/product-stage3-known-truth-result/2",
            "protocol_sha256": "a" * 64,
            "development_only": True,
        }),
        encoding="utf-8",
    )
    assert main_window._is_stage3_result_json_path(target)

    current_result = object()
    current_protocol = object()
    current_bundle = tmp_path / "current_bundle"
    main_window._stage3_result = current_result
    main_window._stage3_protocol = current_protocol
    main_window._stage3_result_historical = False
    main_window._stage3_bundle_dir = current_bundle
    main_window._stage3_status.setText("現在の比較表示")
    main_window._stage3_btn_report.setEnabled(True)
    messages = []
    monkeypatch.setattr(
        "src.gui.app_window.QMessageBox.critical",
        lambda _parent, _title, message: messages.append(message),
    )
    monkeypatch.setattr(
        main_window,
        "_show_stage3_report",
        lambda: pytest.fail("obsolete result must not be displayed"),
    )

    main_window._load_stage3_result_path(target)

    assert messages and "古い形式" in messages[0]
    assert main_window._stage3_result is current_result
    assert main_window._stage3_protocol is current_protocol
    assert main_window._stage3_bundle_dir == current_bundle
    assert not main_window._stage3_result_historical
    assert main_window._stage3_status.text() == "現在の比較表示"
    assert main_window._stage3_btn_report.isEnabled()


def test_display_only_stage2_result_never_enables_stage3_start(main_window):
    main_window._popt_worker = None
    main_window._popt_stage2_result = SimpleNamespace(
        step2_passed=True,
        technical_complete=True,
        scientific_usable_for_stage3_design=True,
        input_content_sha256="a" * 64,
    )
    main_window._stage2_result_current_run = False

    main_window._refresh_stage3_controls()

    assert not main_window._stage3_btn_start.isEnabled()
    assert "表示専用" in main_window._stage3_btn_start.toolTip() or (
        "display-only" in main_window._stage3_btn_start.toolTip().lower())


def test_stage3_generation_guard_rejects_stale_progress(main_window):
    current = object()
    stale = object()
    try:
        main_window._stage3_worker = current
        main_window._stage3_active_generation = 7
        main_window._stage3_scope_dirty = False
        main_window._stage3_progress.setRange(0, 100)
        main_window._stage3_progress.setValue(12)

        main_window._on_stage3_progress(80, 100, stale, 6)
        assert main_window._stage3_progress.value() == 12

        main_window._on_stage3_phase(
            "input_fingerprint", "入力画像を確認しています。", current, 7)
        expected = "入力画像を確認中です。"
        assert main_window._stage3_status.text() == expected
        assert main_window._stage3_status.toolTip() == expected
        assert "input_fingerprint" not in main_window._stage3_status.toolTip()

        main_window._stage3_worker = None
        main_window._stage3_active_generation = None
    finally:
        main_window._stage3_worker = None


def test_stage3_overall_progress_is_monotonic_across_core_phases(
    main_window,
):
    worker = object()
    generation = 8
    main_window._stage3_worker = worker
    main_window._stage3_active_generation = generation
    main_window._stage3_scope_dirty = False
    main_window._stage3_overall_progress.reset()
    main_window._stage3_progress_guard_count = 16
    main_window._stage3_progress_run_count = 44

    values = []
    maxima = []

    def record_working_progress() -> None:
        value = main_window._stage3_progress.value()
        maximum = main_window._stage3_progress.maximum()
        values.append(value)
        maxima.append(maximum)
        assert 0 <= value < maximum

    main_window._on_stage3_progress(16, 44, worker, generation)
    record_working_progress()
    main_window._on_stage3_phase(
        "primary_selected", "主方式を選びました。", worker, generation)
    record_working_progress()
    main_window._on_stage3_phase(
        "primary_full_bank", "空間処理を比較しています。", worker, generation)
    record_working_progress()
    main_window._on_stage3_progress(44, 44, worker, generation)
    record_working_progress()
    main_window._on_stage3_phase(
        "aggregation", "結果を集計しています。", worker, generation)
    record_working_progress()

    assert all(
        earlier <= later
        for earlier, later in zip(values, values[1:])
    )
    assert len(set(maxima)) == 1

    main_window._stage3_worker = None
    main_window._stage3_active_generation = None


def test_stage3_start_preview_hides_internal_condition_ids(main_window):
    pairs = (
        ("translation_subpixel", "translation"),
        ("translation_observed", "translation"),
        ("sinusoidal_short", "sinusoidal"),
        ("sinusoidal_medium", "sinusoidal"),
        ("sinusoidal_long", "sinusoidal"),
        ("local_sharp", "local"),
        ("local_medium", "local"),
        ("local_broad", "local"),
    )
    cases = tuple(
        SimpleNamespace(
            case_id=(
                f"{pair}_clean" if replica == 0
                else f"{pair}_noisy_r{replica:02d}"),
            truth_pair_id=pair,
            kind=kind,
            noise_variant=replica > 0,
        )
        for pair, kind in pairs
        for replica in range(4)
    )
    post_grid = tuple(
        (f"internal_{smoothing}_{window}_{regularization}",
         smoothing, window, regularization)
        for smoothing in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
        for window in (1, 3, 5, 7)
        for regularization in (0.0, 5.0, 10.0, 20.0, 40.0)
    )
    protocol = SimpleNamespace(
        provisional_subset_size_px=7,
        core_candidates=(SimpleNamespace(subset_size_px=7),),
        subpixel_modes=(
            "parabola", "gaussian", "icgn_bspline3", "icgn_bspline5"),
        preferred_primary_mode="icgn_bspline5",
        guard_case_ids=(
            "translation_subpixel_clean", "sinusoidal_short_clean",
            "sinusoidal_short_noisy_r01", "local_sharp_noisy_r01"),
        guard_run_inventory=tuple(range(16)),
        primary_completion_case_ids=tuple(range(28)),
        case_specs=cases,
        postprocess_grid=post_grid,
        estimated_dic_run_count=44,
        estimated_postprocess_evaluation_count=3840,
        patch_roi_xywh=(0, 0, 32, 32),
    )
    stage2_result = SimpleNamespace(
        frame_count=4,
        full_recording_elapsed_seconds=2.0,
        roi_xywh=(0, 0, 32, 32),
    )

    text = main_window._stage3_plan_summary(
        protocol, stage2_result, Path.cwd())

    for internal_id in (
        "translation_subpixel", "translation_observed", "sinusoidal_short",
        "sinusoidal_medium", "local_sharp", "internal_", "bicubic", "bspline5",
    ):
        assert internal_id not in text
    assert text.count("\n") == 1
    for explanation in (
        "サブセット 7×7",
        "補間方法 4種類",
        "空間処理 120通り",
        "画像解析 44回",
    ):
        assert explanation in text
    for forbidden in ("工程", "リスク", "条件", "STAGE", "Stage"):
        assert forbidden not in text


def test_stop_request_rejects_a_result_already_queued_for_delivery(
    main_window,
):
    class TerminalWorker:
        stopped = False

        def stop(self):
            self.stopped = True

    worker = TerminalWorker()
    main_window._stage3_worker = worker
    main_window._stage3_active_generation = 11
    main_window._stage3_scope_dirty = False
    main_window._stage3_result = None
    main_window._stage3_cancel_requested = False
    main_window._stage3_overall_progress.reset()
    main_window._stage3_progress_guard_count = 16
    main_window._stage3_progress_run_count = 44
    main_window._on_stage3_phase(
        "aggregation", "結果を集計しています。", worker, 11)
    progress_before_stop = main_window._stage3_progress.value()
    assert progress_before_stop < main_window._stage3_progress.maximum()

    # The worker body may already have returned while its done signal is still
    # queued.  Clicking Stop must reject that queued result as well.
    main_window._toggle_stage3_known_truth()
    assert worker.stopped
    assert main_window._stage3_cancel_requested

    queued_result = SimpleNamespace(
        status="development_complete",
        technical_complete=True,
        development_only=True,
        final_qualification=False,
        apply_authorized=False,
        holdout_opened=False,
    )
    main_window._on_stage3_done(
        queued_result, Path.cwd(), worker, 11)

    assert main_window._stage3_result is None
    assert not main_window._stage3_btn_report.isEnabled()
    assert "停止" in main_window._stage3_status.text() or (
        "stopped" in main_window._stage3_status.text().lower())
    assert main_window._stage3_progress.value() == progress_before_stop
    assert (
        main_window._stage3_progress.value()
        < main_window._stage3_progress.maximum()
    )

    main_window._stage3_worker = None
    main_window._stage3_active_generation = None
    main_window._stage3_cancel_requested = False


def test_completed_result_uses_development_usable_as_the_only_next_step_authority(
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    from src.core import optimizer_stage3_known_truth as stage3

    class StrictResult:
        status = "development_complete"
        technical_complete = True
        development_usable = False
        development_only = True
        final_qualification = False
        apply_authorized = False
        holdout_opened = False
        core_shortlist_ids = ("core-still-present",)
        postprocess_shortlist_ids = ()

        def to_json(self):
            return '{"strict": true}'

        @classmethod
        def from_json(cls, text):
            assert text == '{"strict": true}'
            return cls()

    monkeypatch.setattr(stage3, "Stage3KnownTruthResult", StrictResult)
    worker = object()
    main_window._stage3_worker = worker
    main_window._stage3_active_generation = 17
    main_window._stage3_scope_dirty = False
    main_window._stage3_cancel_requested = False
    shown = []

    from src.gui import stage3_report_dialog
    monkeypatch.setattr(
        stage3_report_dialog,
        "write_stage3_result_bundle",
        lambda *_args, **_kwargs: tmp_path / "saved",
    )
    monkeypatch.setattr(
        main_window, "_show_stage3_report", lambda: shown.append(True))
    result = StrictResult()

    main_window._on_stage3_done(result, tmp_path, worker, 17)

    assert type(main_window._stage3_result) is StrictResult
    assert main_window._stage3_btn_report.isEnabled()
    assert shown == [True]
    assert "比較できる結果がありません" in main_window._stage3_status.text()
    assert "独立確認" not in main_window._stage3_status.text()
    assert (
        main_window._stage3_progress.value()
        == main_window._stage3_progress.maximum()
    )

    main_window._stage3_worker = None
    main_window._stage3_active_generation = None
    main_window._stage3_result = None


def test_close_request_poisons_stage3_done_even_after_thread_body_returned(
    main_window,
):
    class TerminalWorker:
        stopped = False

        def isRunning(self):
            return False

        def stop(self):
            self.stopped = True

        def wait(self, _milliseconds):
            return True

    class CloseEvent:
        ignored = False

        def ignore(self):
            self.ignored = True

    worker = TerminalWorker()
    event = CloseEvent()
    main_window._stage3_worker = worker
    main_window._stage3_active_generation = 19
    main_window._stage3_scope_dirty = False
    main_window._stage3_cancel_requested = False
    main_window._stage3_result = None
    main_window._shell_force_close = True

    main_window.closeEvent(event)

    assert event.ignored
    assert worker.stopped
    assert main_window._stage3_cancel_requested
    assert main_window._stage3_scope_dirty

    queued_result = SimpleNamespace(
        status="development_complete",
        technical_complete=True,
        development_usable=True,
        development_only=True,
        final_qualification=False,
        apply_authorized=False,
        holdout_opened=False,
    )
    main_window._on_stage3_done(
        queued_result, Path.cwd(), worker, 19)
    assert main_window._stage3_result is None

    main_window._stage3_worker = None
    main_window._stage3_active_generation = None
    main_window._stage3_cancel_requested = False
    main_window._stage3_scope_dirty = False
    main_window._shell_force_close = False


def test_done_rejects_attribute_lookalike_before_saving_or_display(
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    worker = object()
    main_window._stage3_worker = worker
    main_window._stage3_active_generation = 21
    main_window._stage3_scope_dirty = False
    main_window._stage3_cancel_requested = False
    main_window._stage3_result = None
    main_window._stage3_overall_progress.reset()
    main_window._stage3_progress_guard_count = 16
    main_window._stage3_progress_run_count = 44
    main_window._on_stage3_phase(
        "aggregation", "結果を集計しています。", worker, 21)
    progress_before_done = main_window._stage3_progress.value()
    assert progress_before_done < main_window._stage3_progress.maximum()

    from src.gui import stage3_report_dialog
    monkeypatch.setattr(
        stage3_report_dialog,
        "write_stage3_result_bundle",
        lambda *_args, **_kwargs: pytest.fail(
            "unverified result must not be saved"),
    )
    monkeypatch.setattr(
        main_window,
        "_show_stage3_report",
        lambda: pytest.fail("unverified result must not be displayed"),
    )
    monkeypatch.setattr(
        "src.gui.app_window.QMessageBox.critical",
        lambda *_args, **_kwargs: None,
    )
    lookalike = SimpleNamespace(
        status="development_complete",
        technical_complete=1,
        development_usable=True,
        development_only=1,
        final_qualification=0,
        apply_authorized=0,
        holdout_opened=0,
        to_json=lambda: "{}",
    )

    main_window._on_stage3_done(
        lookalike, tmp_path, worker, 21)

    assert main_window._stage3_result is None
    assert not main_window._stage3_btn_report.isEnabled()
    assert "使いません" in main_window._stage3_status.text()
    assert main_window._stage3_progress.value() == progress_before_done
    assert (
        main_window._stage3_progress.value()
        < main_window._stage3_progress.maximum()
    )

    main_window._stage3_worker = None
    main_window._stage3_active_generation = None


def test_worker_rehashes_fresh_input_and_rejects_changed_content_before_dic(
    app,
    monkeypatch,
    tmp_path: Path,
):
    core = ModuleType("src.core.optimizer_stage3_known_truth")

    class Cancelled(RuntimeError):
        pass

    class Store:
        def __init__(self, *_args, **_kwargs):
            pytest.fail("checkpoint store must not open after identity mismatch")

    core.Stage3KnownTruthCancelled = Cancelled
    core.Stage3CheckpointStore = Store
    core.build_stage3_known_truth_protocol = lambda *_args, **_kwargs: pytest.fail(
        "protocol must not be rebuilt after identity mismatch")
    core.run_stage3_known_truth = lambda *_args, **_kwargs: pytest.fail(
        "DIC must not run after identity mismatch")
    monkeypatch.setitem(sys.modules, core.__name__, core)

    from src.core import simple_optimizer_resume

    identity = SimpleNamespace(
        source_path="C:/fixture/input.tif",
        source_mode="multipage_tif",
        analysis_start=0,
        analysis_end=4,
        analysis_step=1,
        frame_count=4,
        content_sha256="changed",
        files=(object(),),
        total_size_bytes=100,
    )
    monkeypatch.setattr(
        simple_optimizer_resume,
        "fingerprint_stage2_input",
        lambda *_args, **_kwargs: identity,
    )

    class Loader:
        closed = False

        def close(self):
            self.closed = True

        def get_frame(self, _index):
            pytest.fail("reference must not be read after identity mismatch")

    loader = Loader()
    recorded = SimpleNamespace(
        source_path=identity.source_path,
        source_mode=identity.source_mode,
        analysis_start=identity.analysis_start,
        analysis_end=identity.analysis_end,
        analysis_step=identity.analysis_step,
        frame_count=identity.frame_count,
        input_content_sha256="original",
        input_file_count=1,
        input_total_size_bytes=100,
    )
    protocol = SimpleNamespace(protocol_sha256="p" * 64)
    worker = _Stage3KnownTruthWorker(
        protocol,
        recorded,
        loader,
        None,
        checkpoint_root=tmp_path / "resume",
        allowed_root=tmp_path,
    )
    errors = []
    completed = []
    worker.error.connect(errors.append)
    worker.done.connect(completed.append)

    worker.run()
    app.processEvents()

    assert errors and "一致しません" in errors[0]
    assert completed == []
    assert loader.closed


def test_worker_uses_core_protocol_and_runner_with_an_injected_engine(
    app,
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    """Check worker/core integration with a fixed identity and an injected engine."""

    from src.core import optimizer_stage3_known_truth as stage3
    from src.core import simple_optimizer_resume
    from src.core.dic_engine import DICResult
    from src.core.optimizer_stage2_full_recording import (
        ValidPointCandidate,
        select_valid_point_plateau,
    )
    from src.core.simple_optimizer_stage2 import (
        Stage2CandidateEvidence,
        Stage2ModeSummary,
        Stage2SimpleOptimizationResult,
    )

    ratios = {5: 0.995, 7: 0.998, 9: 0.999}
    selection = select_valid_point_plateau(tuple(
        ValidPointCandidate(size, ratio, True)
        for size, ratio in ratios.items()
    ))
    candidates = tuple(
        Stage2CandidateEvidence(
            subset_size_px=size,
            valid_point_count=round(ratio * 1_000),
            expected_point_count=1_000,
            valid_point_ratio=ratio,
            search_resolved=True,
            search_resolution_reason="GUI integration fixture",
        )
        for size, ratio in ratios.items()
    )
    quantiles = {
        "finite_count": 3,
        "median": 0.2,
        "p95": 0.4,
        "maximum": 0.5,
    }

    def mode_summary(mode: str) -> Stage2ModeSummary:
        return Stage2ModeSummary(
            mode=mode,
            classification="local",
            classification_reason="GUI integration fixture",
            winning_vote_fraction=1.0,
            pair_count=3,
            point_count=300,
            valid_point_count=299,
            valid_point_fraction=299 / 300,
            resolved_pair_count=3,
            resolved_pair_fraction=1.0,
            maximum_consecutive_unresolved_pairs=0,
            state_counts={
                "neutral": 0,
                "active_classified": 3,
                "active_ambiguous": 0,
                "qc_invalid": 0,
            },
            classification_counts={
                "global_rigid": 0,
                "uniaxial": 0,
                "local": 3,
                "mixed": 0,
                "unknown": 0,
            },
            motion_median_px=dict(quantiles),
            motion_p95_px=dict(quantiles),
            absolute_affine_gradient=dict(quantiles),
            absolute_principal_strain=dict(quantiles),
            local_residual_support_fraction=dict(quantiles),
        )

    roi = (4, 4, 120, 120)
    stage2_result = Stage2SimpleOptimizationResult(
        source_path="C:/fixture/input.tif",
        source_mode="multipage_tif",
        analysis_start=0,
        analysis_end=4,
        analysis_step=1,
        frame_count=4,
        roi_xywh=roi,
        selected_subset_size_px=5,
        comparison_step_size_px=4,
        search_range_px=8,
        candidates=candidates,
        plateau_selection=selection,
        fixed_reference=mode_summary("fixed"),
        adjacent_reference=mode_summary("adjacent"),
        union_resolved_pair_count=3,
        union_resolved_pair_fraction=1.0,
        maximum_consecutive_both_unresolved_pairs=0,
        observed_active_deformation_classes=("local",),
        reference_mode_interpretation="reference_consistent",
        technical_complete=True,
        scientific_usable_for_stage3_design=True,
        step2_passed=True,
        preliminary_elapsed_seconds=1.0,
        full_recording_elapsed_seconds=2.0,
        input_content_sha256="a" * 64,
        input_file_count=1,
        input_total_size_bytes=1234,
        run_contract_sha256="b" * 64,
        checkpoint_chunk_size=64,
        checkpoint_chunk_count=1,
        checkpoint_chunk_sha256=("c" * 64,),
        checkpoint_run_path="C:/fixture/checkpoint",
    )
    rng = np.random.default_rng(20260816)
    reference = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)

    class _RecordingEngine:
        def __init__(self, params):
            self.params = params
            self.reference = None
            self.roi = None

        def set_reference_image(self, image, roi_value):
            self.reference = np.asarray(image)
            self.roi = tuple(int(value) for value in roi_value)

        def process_frame(self, _image):
            assert self.reference is not None and self.roi is not None
            height, width = self.reference.shape[:2]
            x0, y0, roi_width, roi_height = self.roi
            half = int(self.params.subset_size) // 2
            xs = np.arange(
                max(half, x0 + half),
                min(width - half, x0 + roi_width - half),
                int(self.params.step_size),
                dtype=np.float32,
            )
            ys = np.arange(
                max(half, y0 + half),
                min(height - half, y0 + roi_height - half),
                int(self.params.step_size),
                dtype=np.float32,
            )
            grid_x, grid_y = np.meshgrid(xs, ys)
            zeros = np.zeros_like(grid_x, dtype=np.float32)
            displacements = np.stack((zeros, zeros), axis=-1)
            return DICResult(
                displacements=displacements,
                correlation=np.ones_like(grid_x, dtype=np.float32),
                exx=zeros.copy(),
                eyy=zeros.copy(),
                exy=zeros.copy(),
                grid_x=grid_x,
                grid_y=grid_y,
                backend="GUI integration fixture",
            )

        def close(self):
            return None

    # The quick comparison recommends 5x5, but the user deliberately chooses
    # another evaluated size.  The worker must rebuild the exact same plan
    # instead of silently falling back to the recommendation.
    protocol = stage3.build_stage3_known_truth_protocol(
        stage2_result, reference, roi, subset_size_px=9)
    assert protocol.provisional_subset_size_px == 9

    identity = SimpleNamespace(
        source_path=stage2_result.source_path,
        source_mode=stage2_result.source_mode,
        analysis_start=stage2_result.analysis_start,
        analysis_end=stage2_result.analysis_end,
        analysis_step=stage2_result.analysis_step,
        frame_count=stage2_result.frame_count,
        content_sha256=stage2_result.input_content_sha256,
        files=tuple(object() for _ in range(stage2_result.input_file_count)),
        total_size_bytes=stage2_result.input_total_size_bytes,
    )
    monkeypatch.setattr(
        simple_optimizer_resume,
        "fingerprint_stage2_input",
        lambda *_args, **_kwargs: identity,
    )

    original_runner = stage3.run_stage3_known_truth

    def run_with_product_contract(
        protocol_value,
        stage2_value,
        reference_value,
        **kwargs,
    ):
        return original_runner(
            protocol_value,
            stage2_value,
            reference_value,
            engine_factory=_RecordingEngine,
            **kwargs,
        )

    monkeypatch.setattr(
        stage3, "run_stage3_known_truth", run_with_product_contract)

    class Loader:
        closed = False

        def get_frame(self, index):
            assert index == 0
            return reference.copy()

        def close(self):
            self.closed = True

    loader = Loader()
    worker = _Stage3KnownTruthWorker(
        protocol,
        stage2_result,
        loader,
        roi,
        checkpoint_root=tmp_path / "resume",
        allowed_root=tmp_path,
    )
    completed = []
    errors = []
    progress = []
    worker.done.connect(completed.append)
    worker.error.connect(errors.append)
    worker.progress.connect(lambda current, total: progress.append((current, total)))

    worker.run()
    app.processEvents()

    assert errors == []
    assert len(completed) == 1
    result = completed[0]
    assert result.protocol.provisional_subset_size_px == 9
    assert result.status == "development_complete"
    assert result.technical_complete is True
    assert len(result.core_evaluations) == 4
    assert result.primary_full_evaluation is not None
    assert len(result.postprocess_evaluations) == 120
    assert len(result.postprocess_strata) == 1920
    assert progress[-1] == (
        protocol.estimated_dic_run_count,
        protocol.estimated_dic_run_count,
    )
    assert loader.closed

    dialog = Stage3ReportDialog()
    dialog.set_result(result)
    candidate_labels = tuple(
        str(point["label"])
        for point in dialog._position_charts["error"].points
    )
    assert len(candidate_labels) == len(result.core_evaluations)
    assert len(set(candidate_labels)) == len(candidate_labels)
    assert [
        len(dialog._spatial_charts[field]["error"].points)
        for field in (
            "smoothing_sigma_grid",
            "strain_window",
            "displacement_regularization",
        )
    ] == [6, 4, 5]
    html = render_stage3_html(result)
    assert html.count("<svg") == 9
    assert "未算出" not in html

    from src.gui import stage3_report_dialog
    accepted = []
    monkeypatch.setattr(
        stage3_report_dialog,
        "write_stage3_result_bundle",
        lambda *_args, **_kwargs: tmp_path / "accepted-bundle",
    )
    monkeypatch.setattr(
        main_window, "_show_stage3_report", lambda: accepted.append(True))
    main_window._stage3_worker = worker
    main_window._stage3_active_generation = 23
    main_window._stage3_scope_dirty = False
    main_window._stage3_cancel_requested = False
    main_window._on_stage3_done(result, tmp_path, worker, 23)
    assert accepted == [True]
    assert type(main_window._stage3_result) is stage3.Stage3KnownTruthResult
    assert main_window._stage3_result.result_sha256 == result.result_sha256
    main_window._stage3_worker = None
    main_window._stage3_active_generation = None

    saved = tmp_path / "stage3-result.json"
    saved.write_text(result.to_json(), encoding="utf-8")
    shown = []
    monkeypatch.setattr(
        main_window, "_show_stage3_report", lambda: shown.append(True))
    main_window._load_stage3_result_path(saved)
    assert main_window._stage3_result_historical is True
    assert main_window._stage3_protocol is None
    assert main_window._stage3_bundle_dir == saved.parent
    assert main_window._stage3_btn_report.isEnabled()
    assert shown == [True]

    # The complete result text written by the application names temporal
    # methods in its limitations.  Dropping that file must still open it as a
    # position and spatial-processing comparison.
    assert "temporal methods are outside this Stage 3A run" in (
        saved.read_text(encoding="utf-8"))
    assert not main_window._is_retired_temporal_result_json_path(saved)
    assert _drop_json_and_record_route(
        app, main_window, monkeypatch, saved) == [("stage3a", saved)]


def _drop_json_and_record_route(app, window, monkeypatch, target: Path):
    """Drop one JSON file on the window and return the loader that received it."""

    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent

    routed = []
    for name, attribute in (
        ("stage3a", "_load_stage3_result_path"),
        ("stage2", "_load_stage2_result_path"),
        ("preset", "_load_preset_path"),
    ):
        monkeypatch.setattr(
            window, attribute,
            lambda path, _name=name: routed.append((_name, Path(path))),
        )
    monkeypatch.setattr(
        window, "_show_retired_temporal_result_notice",
        lambda: routed.append(("retired", target)),
    )
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(target))])
    event = QDropEvent(
        QPointF(10.0, 10.0),
        Qt.CopyAction,
        mime,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    window.dropEvent(event)
    app.processEvents()
    return routed


def _saved_stage3a_result_payload() -> dict:
    """Return Stage 3A result fields with the limitations every saved file has."""

    from src.core import optimizer_stage3_known_truth as stage3

    limitations = list(
        stage3.Stage3KnownTruthProtocol.__dataclass_fields__[
            "limitations"].default)
    # The registered limitations name temporal methods.  A saved Stage 3A
    # result therefore always contains that word outside its schema.
    assert any("temporal" in item for item in limitations)
    payload = _DisplayResult().to_public_dict()
    payload["schema"] = stage3.RESULT_SCHEMA
    payload["limitations"] = limitations
    payload["protocol"]["schema"] = stage3.PROTOCOL_SCHEMA
    payload["protocol"]["limitations"] = limitations
    return payload


def test_saved_stage3a_result_text_drops_into_the_stage3a_loader(
    app,
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    target = tmp_path / "stage3a-result.json"
    target.write_text(
        json.dumps(
            _saved_stage3a_result_payload(), ensure_ascii=False,
            sort_keys=True, indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    assert not main_window._is_retired_temporal_result_json_path(target)
    assert main_window._is_stage3_result_json_path(target)
    assert _drop_json_and_record_route(
        app, main_window, monkeypatch, target) == [("stage3a", target)]


@pytest.mark.parametrize("damage", ("truncated", "oversized"))
def test_unreadable_stage3a_result_reaches_the_stage3a_loader(
    app,
    main_window,
    monkeypatch,
    tmp_path: Path,
    damage: str,
):
    """Damaged or oversized Stage 3A text is rejected by its own loader."""

    from src.gui import app_window

    text = json.dumps(
        _saved_stage3a_result_payload(), ensure_ascii=False,
        sort_keys=True, indent=2,
    )
    # The Stage 3A protocol shares this field name with temporal results.
    assert '"postprocess_grid"' in text
    if damage == "truncated":
        text = text[:-20]
        with pytest.raises(json.JSONDecodeError):
            json.loads(text)
    target = tmp_path / "unreadable-stage3a.json"
    target.write_bytes(text.encode("utf-8"))
    if damage == "oversized":
        # One byte over the limit: the whole text is inspected but not parsed.
        limit = target.stat().st_size - 1
        monkeypatch.setattr(
            app_window, "_MAX_RETIRED_TEMPORAL_RESULT_JSON_BYTES", limit)
        monkeypatch.setattr(app_window, "_MAX_STAGE3_RESULT_JSON_BYTES", limit)

    assert not main_window._is_retired_temporal_result_json_path(target)
    assert _drop_json_and_record_route(
        app, main_window, monkeypatch, target) == [("stage3a", target)]


def test_stage3a_checkpoint_contract_never_enters_preset_loading(
    app,
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    """A Stage 3 schema nested in an envelope still reaches a strict loader."""

    from src.core import optimizer_stage3_known_truth as stage3

    protocol = _saved_stage3a_result_payload()["protocol"]
    envelope = {
        "payload": {
            "schema": stage3.CHECKPOINT_CONTRACT_SCHEMA,
            "protocol_sha256": protocol["protocol_sha256"],
            "protocol": protocol,
        },
        "self_sha256": "c" * 64,
    }
    target = tmp_path / "contract.json"
    target.write_text(json.dumps(envelope, ensure_ascii=False), encoding="utf-8")

    assert not main_window._is_retired_temporal_result_json_path(target)
    assert _drop_json_and_record_route(
        app, main_window, monkeypatch, target) == [("stage3a", target)]


@pytest.mark.parametrize(
    "schema",
    (
        "shinari/product-stage3-temporal-result/5",
        "shinari/product-stage3-temporal-result/999",
        "shinari/product-stage3b-result/1",
    ),
)
@pytest.mark.parametrize("damage", ("truncated", "oversized"))
def test_unreadable_temporal_result_gets_the_retired_notice(
    app,
    main_window,
    monkeypatch,
    tmp_path: Path,
    schema: str,
    damage: str,
):
    """A temporal schema value keeps damaged or oversized files out of presets."""

    from src.gui import app_window

    text = json.dumps({"schema": schema, "padding": "x" * 400})
    if damage == "truncated":
        text = text[:-20]
        with pytest.raises(json.JSONDecodeError):
            json.loads(text)
    else:
        monkeypatch.setattr(
            app_window, "_MAX_RETIRED_TEMPORAL_RESULT_JSON_BYTES", 128)
    target = tmp_path / "unreadable-stage3b.json"
    target.write_text(text, encoding="utf-8")

    assert main_window._is_retired_temporal_result_json_path(target)
    assert _drop_json_and_record_route(
        app, main_window, monkeypatch, target) == [("retired", target)]


@pytest.mark.parametrize(
    "payload",
    (
        {"stage3a_result_sha256": "a" * 64},
        {"temporal_arms": []},
        {"arm_evaluations": []},
        {"aggregate_evaluations": []},
        {"correlation_peak_path_status": "not_evaluated"},
        # Shared with the Stage 3A protocol, which names its own schema.
        {"postprocess_grid": []},
        {
            "schema": "shinari/product-stage3-temporal-protocol/2",
            "postprocess_grid": [],
        },
    ),
)
def test_one_key_of_a_saved_temporal_result_is_enough_to_recognize_it(
    main_window, tmp_path: Path, payload,
):
    target = tmp_path / "temporal.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    assert main_window._is_retired_temporal_result_json_path(target)


def test_oversized_json_with_a_temporal_key_is_recognized(
    main_window, monkeypatch, tmp_path: Path,
):
    from src.gui import app_window

    monkeypatch.setattr(
        app_window, "_MAX_RETIRED_TEMPORAL_RESULT_JSON_BYTES", 96)
    target = tmp_path / "oversized-temporal.json"
    target.write_text(json.dumps({
        "aggregate_evaluations": [],
        "padding": "x" * 200,
    }), encoding="utf-8")

    assert main_window._is_retired_temporal_result_json_path(target)


def _temporal_result_file(tmp_path: Path) -> Path:
    target = tmp_path / "temporal-result.json"
    target.write_text(json.dumps({
        "schema": "shinari/product-stage3-temporal-result/5",
        "stage3a_result_sha256": "a" * 64,
        "subset_size": 99,
    }), encoding="utf-8")
    return target


def test_dropped_temporal_result_is_refused_and_changes_no_setting(
    app, main_window, monkeypatch, tmp_path: Path,
):
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent

    notices = []
    monkeypatch.setattr(
        QMessageBox, "information",
        lambda _parent, title, message, *args: notices.append((title, message)),
    )
    monkeypatch.setattr(
        main_window, "_load_preset_path",
        lambda _path: pytest.fail("a temporal result must never become a preset"))
    before = main_window._optimizer_settings_snapshot()
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(_temporal_result_file(tmp_path)))])

    main_window.dropEvent(QDropEvent(
        QPointF(10.0, 10.0), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
    app.processEvents()

    assert len(notices) == 1
    assert "廃止" in notices[0][1] and "report.html" in notices[0][1]
    assert main_window._optimizer_settings_snapshot() == before
    assert main_window._stage3_result is None


def test_opening_a_temporal_result_as_a_saved_comparison_explains_the_removal(
    main_window, monkeypatch, tmp_path: Path,
):
    notices = []
    monkeypatch.setattr(
        QMessageBox, "information",
        lambda _parent, _title, message, *args: notices.append(message),
    )
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda *_args: pytest.fail("this is a removed feature, not damage"),
    )

    main_window._load_stage3_result_path(_temporal_result_file(tmp_path))

    assert len(notices) == 1
    assert main_window._stage3_result is None
    assert not hasattr(main_window, "_stage3b_worker")


def _saved_protocol_file(tmp_path: Path) -> Path:
    """Write the protocol.json that a saved comparison keeps beside result.json."""

    protocol = _saved_stage3a_result_payload()["protocol"]
    # This key is also a mark of the retired temporal results.
    assert "postprocess_grid" in protocol
    target = tmp_path / "protocol.json"
    target.write_text(
        json.dumps(protocol, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


@pytest.mark.parametrize("route", ("menu", "drop"))
def test_protocol_json_is_not_reported_as_a_removed_comparison(
    app, main_window, monkeypatch, tmp_path: Path, route: str,
):
    """It belongs to the current comparison, so the removal notice would be false."""

    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent

    from src.gui import app_window

    target = _saved_protocol_file(tmp_path)
    errors = []
    monkeypatch.setattr(
        QMessageBox, "information",
        lambda *_args: pytest.fail("this comparison was not removed"),
    )
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda _parent, _title, message, *args: errors.append(message),
    )
    monkeypatch.setattr(
        main_window, "_load_preset_path",
        lambda _path: pytest.fail("a protocol must never become a preset"),
    )
    before = main_window._optimizer_settings_snapshot()

    assert not main_window._is_retired_temporal_result_json_path(target)
    if route == "menu":
        monkeypatch.setattr(
            app_window.QFileDialog, "getOpenFileName",
            lambda *_args, **_kwargs: (str(target), ""),
        )
        main_window._load_stage3_result()
    else:
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(target))])
        main_window.dropEvent(QDropEvent(
            QPointF(10.0, 10.0), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
        app.processEvents()

    assert len(errors) == 1
    assert "読み込めませんでした" in errors[0]
    assert main_window._stage3_result is None
    assert main_window._optimizer_settings_snapshot() == before


def test_stage3_buttons_stay_reachable_at_820_by_620(app, main_window):
    main_window.resize(820, 620)
    main_window._tabs_panel.setCurrentIndex(3)
    main_window.show()
    app.processEvents()
    assert main_window.width() == 820
    assert main_window.height() == 620
    ancestor = main_window._stage3_btn_start.parentWidget()
    while ancestor is not None and not isinstance(ancestor, QScrollArea):
        ancestor = ancestor.parentWidget()
    assert isinstance(ancestor, QScrollArea)
    assert ancestor.horizontalScrollBar().maximum() == 0
    ancestor.verticalScrollBar().setValue(ancestor.verticalScrollBar().maximum())
    app.processEvents()

    for button in (
        main_window._stage3_btn_start,
        main_window._stage3_btn_report,
    ):
        top_left = button.mapTo(ancestor.viewport(), QPoint(0, 0))
        bottom_right = button.mapTo(
            ancestor.viewport(), button.rect().bottomRight())
        assert top_left.x() >= 0
        assert bottom_right.x() < ancestor.viewport().width()
        assert top_left.y() < ancestor.viewport().height()
        assert bottom_right.y() >= 0


def test_batch_page_scroll_keeps_small_main_window_and_run_button_reachable(
    app, main_window,
):
    main_window.resize(820, 620)
    main_window._mode_tabs.setCurrentIndex(1)
    main_window.show()
    app.processEvents()

    scroll = main_window._batch_scroll
    assert isinstance(scroll, QScrollArea)
    assert main_window.size().width() == 820
    assert main_window.size().height() == 620
    assert scroll.verticalScrollBar().maximum() > 0
    scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
    app.processEvents()
    top_left = main_window._batch_panel._btn_run.mapTo(
        scroll.viewport(), QPoint(0, 0))
    bottom_right = main_window._batch_panel._btn_run.mapTo(
        scroll.viewport(),
        main_window._batch_panel._btn_run.rect().bottomRight(),
    )
    assert top_left.y() >= 0
    assert bottom_right.y() < scroll.viewport().height()


def _stage3_ready_to_start(main_window, monkeypatch, scale: float = 0.0):
    """Reach the scale check, with every step after it recorded by name."""

    reached = []
    monkeypatch.setattr(main_window, "_stage3_start_preflight_reason", lambda: "")
    main_window._spin_scale.setValue(scale)

    def prepare():
        reached.append(("prepare", main_window._spin_scale.value()))
        raise ValueError("stop after the scale check")

    monkeypatch.setattr(main_window, "_prepare_stage3_protocol", prepare)
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda _parent, _title, _message, *args: reached.append(("stopped", None)),
    )
    return reached


def test_start_asks_for_a_missing_scale_and_continues_with_the_answer(
    main_window, monkeypatch,
):
    from src.gui import app_window

    reached = _stage3_ready_to_start(main_window, monkeypatch)
    asked = []

    def get_double(_parent, title, label, value, minimum, maximum, decimals):
        asked.append((title, label, value, minimum, maximum, decimals))
        return 0.025, True

    monkeypatch.setattr(app_window.QInputDialog, "getDouble", get_double)

    main_window._toggle_stage3_known_truth()

    assert len(asked) == 1
    assert "スケール mm/px:" in asked[0][1]
    assert asked[0][2] == 0.0 and asked[0][3] == 0.0
    assert asked[0][4] == main_window._spin_scale.maximum()
    assert main_window._spin_scale.value() == 0.025
    assert reached == [("prepare", 0.025), ("stopped", None)]


def test_cancelling_the_scale_starts_nothing_and_says_why(main_window, monkeypatch):
    from src.gui import app_window

    reached = _stage3_ready_to_start(main_window, monkeypatch)
    monkeypatch.setattr(
        app_window.QInputDialog, "getDouble",
        lambda *_args: (0.0, False),
    )

    main_window._toggle_stage3_known_truth()

    assert reached == []
    assert main_window._spin_scale.value() == 0.0
    assert main_window._stage3_worker is None
    assert main_window._stage3_status.text() == "スケール未入力のため開始しませんでした"


def _press_ok_on_the_next_input_dialog(app):
    """Press OK on the real prompt once it opens; return what it showed."""

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QInputDialog

    shown = []
    polls = [0]

    def press_ok():
        dialog = app.activeModalWidget()
        if isinstance(dialog, QInputDialog):
            shown.append((dialog.doubleValue(), dialog.doubleMinimum()))
            dialog.accept()
        elif polls[0] < 500:
            polls[0] += 1
            QTimer.singleShot(10, press_ok)

    QTimer.singleShot(0, press_ok)
    return shown


def test_pressing_ok_on_the_untouched_real_prompt_starts_nothing(
    app, main_window, monkeypatch,
):
    """An untouched prompt is no answer, so no invented scale reaches the record."""

    reached = _stage3_ready_to_start(main_window, monkeypatch)
    shown = _press_ok_on_the_next_input_dialog(app)

    main_window._toggle_stage3_known_truth()

    assert shown == [(0.0, 0.0)]
    assert reached == []
    assert main_window._spin_scale.value() == 0.0
    assert main_window._stage3_status.text() == "スケール未入力のため開始しませんでした"


@pytest.mark.parametrize("scale_before", (0.0, 0.05))
def test_declining_the_confirmation_puts_the_scale_back(
    main_window, monkeypatch, scale_before,
):
    from src.gui import app_window

    _stage3_ready_to_start(main_window, monkeypatch, scale=scale_before)
    protocol = SimpleNamespace(case_specs=())
    monkeypatch.setattr(
        main_window, "_prepare_stage3_protocol",
        lambda: (protocol, None, Path("output"), Path("resume")),
    )
    monkeypatch.setattr(main_window, "_stage3_plan_summary", lambda *_args: "plan")
    monkeypatch.setattr(
        app_window.QInputDialog, "getDouble", lambda *_args: (0.025, True))
    during_the_question = []

    def question(*_args):
        during_the_question.append(main_window._spin_scale.value())
        return QMessageBox.No

    monkeypatch.setattr(QMessageBox, "question", question)

    main_window._toggle_stage3_known_truth()

    assert during_the_question == [scale_before or 0.025]
    assert main_window._spin_scale.value() == scale_before
    assert main_window._stage3_worker is None
    assert main_window._stage3_status.text() == "比較を開始しませんでした。"


def test_a_scale_already_set_is_not_asked_again(main_window, monkeypatch):
    from src.gui import app_window

    reached = _stage3_ready_to_start(main_window, monkeypatch, scale=0.05)
    monkeypatch.setattr(
        app_window.QInputDialog, "getDouble",
        lambda *_args: pytest.fail("the scale is already set"),
    )

    main_window._toggle_stage3_known_truth()

    assert reached == [("prepare", 0.05), ("stopped", None)]


def test_start_from_the_subset_screen_goes_through_the_same_scale_check(
    main_window, monkeypatch,
):
    from src.gui import app_window

    reached = _stage3_ready_to_start(main_window, monkeypatch)
    main_window._popt_stage2_result = SimpleNamespace(
        candidates=(SimpleNamespace(subset_size_px=21),),
        selected_subset_size_px=21,
    )
    monkeypatch.setattr(
        app_window.QInputDialog, "getDouble", lambda *_args: (0.0, False))

    main_window._start_stage3_from_subset(21)

    assert reached == []
    assert main_window._stage3_status.text() == "スケール未入力のため開始しませんでした"


def test_confirmation_names_the_shortest_wavelength_in_both_units(main_window):
    protocol = SimpleNamespace(
        pixel_scale_mm_per_px=0.025,
        case_specs=(
            SimpleNamespace(truth_pair_id="translation_subpixel", period_xy_px=(1.0, 1.0)),
            SimpleNamespace(truth_pair_id="sinusoidal_short", period_xy_px=(58.0, 58.0)),
        ),
    )

    assert main_window._stage3_short_wave_line(protocol) == (
        "最短の検査波長は λ = 58 px（1.45 mm）です。")
    assert main_window._stage3_short_wave_line(SimpleNamespace()) == ""


def test_sidebar_tooltip_says_the_scale_is_needed_and_what_for(main_window):
    tooltip = main_window._stage3_group.toolTip()
    assert "スケール mm/px" in tooltip
    assert "実寸で示すためだけに使います" in tooltip


@pytest.fixture(autouse=True)
def _release_created_test_objects(monkeypatch):
    created = []
    original = Stage3ReportDialog.__init__
    def tracked_init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        created.append(self)
    monkeypatch.setattr(Stage3ReportDialog, "__init__", tracked_init)
    yield
    for obj in reversed(created):
        from shiboken6 import isValid
        if isValid(obj):
            obj.close()
            obj.deleteLater()


def test_stage3_result_with_the_bicubic_candidate_asks_to_run_again(
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    from src.i18n import tr

    target = tmp_path / "legacy_bicubic.json"
    target.write_text(
        json.dumps({
            "schema": "shinari/product-stage3-known-truth-result/3",
            "subpixel_modes": ["parabola", "gaussian", "icgn_bicubic", "icgn_bspline5"],
            "development_only": True,
        }),
        encoding="utf-8",
    )
    assert main_window._is_stage3_result_json_path(target)

    current_result = object()
    current_protocol = object()
    current_bundle = tmp_path / "current_bundle"
    main_window._stage3_result = current_result
    main_window._stage3_protocol = current_protocol
    main_window._stage3_result_historical = False
    main_window._stage3_bundle_dir = current_bundle
    main_window._stage3_status.setText("現在の比較表示")
    main_window._stage3_btn_report.setEnabled(True)
    messages = []
    monkeypatch.setattr(
        "src.gui.app_window.QMessageBox.critical",
        lambda _parent, _title, message: messages.append(message),
    )
    monkeypatch.setattr(
        main_window,
        "_show_stage3_report",
        lambda: pytest.fail("obsolete result must not be displayed"),
    )

    main_window._load_stage3_result_path(target)

    assert messages == [tr("旧版の比較結果です。比較をやり直してください。")]
    assert main_window._stage3_result is current_result
    assert main_window._stage3_protocol is current_protocol
    assert main_window._stage3_bundle_dir == current_bundle
    assert not main_window._stage3_result_historical
    assert main_window._stage3_status.text() == "現在の比較表示"
    assert main_window._stage3_btn_report.isEnabled()


class _Uint8ReferenceLoader:
    def __init__(self):
        self.frame = np.arange(32 * 32, dtype=np.uint8).reshape(32, 32)
        self.closed = False

    def get_frame(self, index):
        assert index == 0
        return self.frame

    def close(self):
        self.closed = True


class _Float32NativeReferenceLoader(_Uint8ReferenceLoader):
    def __init__(self):
        super().__init__()
        self.frame = (2.889 + .004 * self.frame.astype(np.float32)).astype(np.float32)

    def source_dtype_name(self):
        return "float32"

    def get_analysis_frame(self, index, *, mode):
        assert index == 0 and mode == "native"
        return self.frame

    def get_frame(self, index):
        raise AssertionError("native input must not read display pixels")


def test_stage3_worker_passes_engine_factory_only_for_native(app, monkeypatch, tmp_path):
    from src.core import optimizer_stage3_known_truth as stage3
    from src.core import simple_optimizer_resume
    identity = SimpleNamespace(source_path="fixture", source_mode="tiff", analysis_start=0,
        analysis_end=2, analysis_step=1, frame_count=2, content_sha256="d" * 64,
        files=("fixture",), total_size_bytes=100)
    result = SimpleNamespace(source_path="fixture", source_mode="tiff", analysis_start=0,
        analysis_end=2, analysis_step=1, frame_count=2, input_content_sha256="d" * 64,
        input_file_count=1, input_total_size_bytes=100)
    protocol = SimpleNamespace(
        protocol_sha256="a" * 64, provisional_subset_size_px=9,
        pixel_scale_mm_per_px=0.025)
    monkeypatch.setattr(simple_optimizer_resume, "fingerprint_stage2_input", lambda *a, **k: identity)
    received = {}
    def build(_result, reference, **kwargs):
        received["reference"] = reference
        received["scale"] = kwargs["pixel_scale_mm_per_px"]
        return protocol
    def run(*args, **kwargs):
        received["keys"] = set(kwargs)
        received["factory"] = kwargs.get("engine_factory")
        raise stage3.Stage3KnownTruthCancelled()
    monkeypatch.setattr(stage3, "build_stage3_known_truth_protocol", build)
    monkeypatch.setattr(stage3, "run_stage3_known_truth", run)
    for native, cls in ((True, _Float32NativeReferenceLoader), (False, _Uint8ReferenceLoader)):
        received.clear()
        loader = cls()
        worker = _Stage3KnownTruthWorker(protocol, result, loader, None,
            checkpoint_root=tmp_path/str(native)/"resume", allowed_root=tmp_path/str(native))
        errors, cancelled = [], []
        worker.error.connect(errors.append)
        worker.cancelled.connect(lambda: cancelled.append(True))
        worker.run()
        assert received["reference"].dtype == (np.float32 if native else np.uint8)
        assert received["scale"] == 0.025
        assert ("engine_factory" in received["keys"]) is native
        if native:
            from src.core.dic_engine import DICParameters
            engine = received["factory"](DICParameters())
            try:
                assert engine.params.extra == {"intensity_mode": "native"}
            finally:
                engine.close()
        assert errors == [] and cancelled == [True]
        assert loader.closed


def test_prepare_stage3_protocol_reads_native_reference(main_window, monkeypatch):
    from src.core import optimizer_stage3_known_truth as stage3
    main_window._popt_stage2_result = SimpleNamespace(
        candidates=(SimpleNamespace(subset_size_px=9),), selected_subset_size_px=9)
    received = []
    scales = []
    def build(_result, reference, **kwargs):
        received.append(reference)
        scales.append(kwargs["pixel_scale_mm_per_px"])
        return SimpleNamespace(protocol_sha256="a" * 64)
    monkeypatch.setattr(stage3, "build_stage3_known_truth_protocol", build)
    main_window._spin_scale.setValue(0.025)
    for native, cls in ((True, _Float32NativeReferenceLoader), (False, _Uint8ReferenceLoader)):
        ranged = cls()
        main_window._loader = SimpleNamespace(raw_total_frames=lambda: 2,
            with_range=lambda **kwargs: ranged, close=lambda: None)
        _protocol, reference_copy, _out, _checkpoint = main_window._prepare_stage3_protocol()
        assert scales[-1] == 0.025
        expected_dtype = np.float32 if native else np.uint8
        assert received[-1].dtype == expected_dtype
        assert np.array_equal(received[-1], ranged.frame)
        assert reference_copy.dtype == expected_dtype
        assert np.array_equal(reference_copy, ranged.frame)
        assert ranged.closed
