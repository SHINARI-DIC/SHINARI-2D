"""Test optimizer worker dispatch, result handling, and GUI controls.

Staged dispatch compares subsets before checking the selected subset on the
full recording. These tests use synthetic reports and stubbed execution.
"""

import dataclasses
from pathlib import Path
from types import SimpleNamespace

from src.core.dic_engine import DICParameters
from src.core.optimizer_stage12_settings import SubsetComparisonSettings
from src.core.simple_optimizer_stage2 import (
    Stage2NoRecommendationResult,
    build_stage2_no_recommendation_result,
)
from src.gui.app_window import _PracticalOptWorker


class _NoRecommendationLoader:
    def __init__(self):
        self.source_path = Path("C:/input/no_complete_subset")
        self.mode = "folder"
        self.start = 0
        self.end = 12
        self.step = 1
        self.closed = False

    def total_frames(self):
        return 12

    def close(self):
        self.closed = True


def _no_recommendation_stage12_report():
    rows = (
        (7, 9_800, 10_000),
        (9, 9_950, 10_000),
        (11, 9_999, 10_000),
    )
    return SimpleNamespace(
        cancelled=False,
        subset_results=tuple(
            SimpleNamespace(
                subset_size=subset,
                valid_point_count=valid,
                total_point_count=total,
                valid_point_ratio=valid / total,
                search_resolved=True,
                search_resolution_reason="within_reliable_edge_limit",
            )
            for subset, valid, total in rows
        ),
        comparison_step_size=5,
        search_range=24,
        timings=SimpleNamespace(total_seconds=3.5),
    )


def _no_recommendation_result():
    return build_stage2_no_recommendation_result(
        _NoRecommendationLoader(),
        None,
        _no_recommendation_stage12_report(),
    )


def test_staged_worker_emits_reports_then_done(
    app, monkeypatch,
):
    from src.core import optimizer_stage12 as stage12
    from src.core import simple_optimizer_stage2 as stage2

    report = object()
    full_report = object()
    captured = {}

    class _FakeStage12:
        def __init__(self, loader, roi, config, **kwargs):
            captured.update(loader=loader, roi=roi, config=config, **kwargs)
        def run(self):
            return report

    class _Loader:
        closed = False

        def total_frames(self):
            return 12

        def close(self):
            self.closed = True

    monkeypatch.setattr(stage12, "Stage12Optimizer", _FakeStage12)
    monkeypatch.setattr(
        stage2,
        "stage12_candidate_evidence",
        lambda _report: ((), SimpleNamespace(selected_subset=17)),
    )
    monkeypatch.setattr(
        stage2, "run_stage2_full_recording",
        lambda *_args, **_kwargs: full_report,
    )
    loader = _Loader()
    worker = _PracticalOptWorker(
        loader, None, SubsetComparisonSettings())
    events = []
    worker.staged_report.connect(lambda value: events.append(("staged", value)))
    worker.stage2_full_result.connect(
        lambda value: events.append(("full", value)))
    worker.done.connect(lambda: events.append(("done", None)))
    worker.run()

    assert captured["config"].subset_min == SubsetComparisonSettings().subset_min
    assert captured["config"].motion_sample_count == 512
    assert captured["config"].low_response_audit_max_frames == 96
    assert captured["config"].event_screening_enabled is True
    assert captured["config"].event_comparison_frame_limit == 64
    assert captured["config"].event_audit_frame_limit == 96
    assert callable(captured["phase_cb"])
    assert events == [
        ("staged", report), ("full", full_report), ("done", None)]
    assert loader.closed is True


def test_staged_worker_publishes_no_recommendation_without_full_recording(
    app, monkeypatch,
):
    """A completed negative comparison is a result, not a worker error."""

    from src.core import optimizer_stage12 as stage12
    from src.core import simple_optimizer_stage2 as stage2

    preliminary = _no_recommendation_stage12_report()
    full_recording_calls = []

    class _FakeStage12:
        def __init__(self, *_args, **_kwargs):
            pass

        def run(self):
            return preliminary

    def forbidden_full_recording(*_args, **_kwargs):
        full_recording_calls.append(True)
        raise AssertionError(
            "a comparison without a recommendation must skip full recording")

    monkeypatch.setattr(stage12, "Stage12Optimizer", _FakeStage12)
    monkeypatch.setattr(
        stage2, "run_stage2_full_recording", forbidden_full_recording)

    loader = _NoRecommendationLoader()
    worker = _PracticalOptWorker(
        loader,
        None,
        SubsetComparisonSettings(),
    )
    staged_reports = []
    completed_without_recommendation = []
    full_results = []
    errors = []
    done = []
    worker.staged_report.connect(staged_reports.append)
    worker.stage2_no_recommendation_result.connect(
        completed_without_recommendation.append)
    worker.stage2_full_result.connect(full_results.append)
    worker.error.connect(errors.append)
    worker.done.connect(lambda: done.append(True))

    worker.run()

    assert full_recording_calls == []
    assert staged_reports == [preliminary]
    assert full_results == []
    assert len(completed_without_recommendation) == 1
    result = completed_without_recommendation[0]
    assert isinstance(result, Stage2NoRecommendationResult)
    assert result.selected_subset_size_px is None
    assert result.plateau_selection.selected_subset is None
    assert tuple(row.subset_size_px for row in result.candidates) == (7, 9, 11)
    assert done == [True]
    assert errors == []
    assert loader.closed is True


def test_staged_worker_maps_comparison_limit_and_zero_to_default(
    app, monkeypatch,
):
    from src.core import optimizer_stage12 as stage12
    from src.core import simple_optimizer_stage2 as stage2

    captured = []

    class _FakeStage12:
        def __init__(self, _loader, _roi, config, **_kwargs):
            captured.append(config)

        def run(self):
            return object()

    class _Loader:
        def total_frames(self):
            return 9000

        def close(self):
            pass

    monkeypatch.setattr(stage12, "Stage12Optimizer", _FakeStage12)
    monkeypatch.setattr(
        stage2,
        "stage12_candidate_evidence",
        lambda _report: ((), SimpleNamespace(selected_subset=17)),
    )
    monkeypatch.setattr(
        stage2, "run_stage2_full_recording",
        lambda *_args, **_kwargs: object(),
    )
    base = SubsetComparisonSettings()
    for requested in (32, 0, 5000):
        worker = _PracticalOptWorker(
            _Loader(), None,
            dataclasses.replace(base, uniform_n_frames=requested))
        worker.run()
    assert [item.event_comparison_frame_limit for item in captured] == [
        32, 64, 64]
    assert all(item.event_audit_frame_limit == 96 for item in captured)


def test_staged_worker_passes_stubbed_auto_worker_count_to_full_recording(
    app, monkeypatch,
):
    """Pass the stubbed automatic worker count to full-recording execution."""
    from src.core import dic_engine
    from src.core import optimizer_stage12 as stage12
    from src.core import simple_optimizer_stage2 as stage2

    class _FakeStage12:
        def __init__(self, *_args, **_kwargs):
            pass

        def run(self):
            return object()

    class _Loader:
        def total_frames(self):
            return 12

        def close(self):
            pass

    captured = []
    monkeypatch.setattr(stage12, "Stage12Optimizer", _FakeStage12)
    monkeypatch.setattr(
        stage2,
        "stage12_candidate_evidence",
        lambda _report: ((), SimpleNamespace(selected_subset=17)),
    )
    monkeypatch.setattr(dic_engine, "_auto_n_workers", lambda: 6)
    monkeypatch.setattr(
        stage2, "run_stage2_full_recording",
        lambda *_args, **kwargs: captured.append(kwargs["worker_threads"]),
    )

    worker = _PracticalOptWorker(
        _Loader(), None, SubsetComparisonSettings(),
        base_params=DICParameters(n_workers=0),
    )
    worker.run()

    assert captured == [6]


def test_no_recommendation_completion_reaches_100_and_keeps_actions_disabled(
    app,
    main_window,
    monkeypatch,
    tmp_path,
):
    """Show the completed result while keeping analysis actions disabled."""

    from src.gui import simple_optimizer_report_dialog as report_dialog

    preliminary = _no_recommendation_stage12_report()
    result = _no_recommendation_result()
    bundle = tmp_path / "saved-comparison"

    def save_expected(received, _root):
        assert received is result
        return bundle

    monkeypatch.setattr(
        report_dialog,
        "write_stage2_result_bundle",
        save_expected,
    )

    worker = SimpleNamespace(
        deleteLater=lambda: None,
        isRunning=lambda: False,
    )
    generation = 83
    monkeypatch.setattr(main_window, "_popt_worker", worker)
    main_window._popt_active_generation = generation
    main_window._optimizer_run_scope_dirty = False
    main_window._popt_cancel_requested = False
    main_window._popt_progress_mode = "staged"
    main_window._popt_overall_progress.reset()
    main_window._popt_progress.setRange(0, 10_000)
    main_window._popt_progress.setValue(3_500)

    main_window._on_popt_staged_report(
        preliminary, worker, generation)
    main_window._on_popt_stage2_full_result(
        result, worker, generation)
    main_window._on_popt_done(worker, generation)
    app.processEvents()

    assert main_window._popt_stage2_result is result
    assert main_window._popt_stage2_bundle_dir == bundle
    assert main_window._stage2_result_current_run is True
    assert main_window._stage3_subset_choice_px is None
    assert main_window._popt_progress.value() == (
        main_window._popt_progress.maximum())
    assert main_window._popt_progress.text().startswith("100")
    assert main_window._btn_optimizer_graph.isEnabled() is True
    assert not hasattr(main_window, "_btn_apply_row")
    assert "推奨なし" in main_window._popt_status.text()

    dialog = main_window._simple_optimizer_report_dialog
    assert dialog is not None
    assert dialog._result is result
    assert dialog._start_stage3.isEnabled() is False
    assert "大きい探索確認済み候補を2件以上" in (
        dialog._start_stage3.toolTip())
    assert "100%" not in dialog._start_stage3.toolTip()
    dialog.hide()
    main_window._on_popt_finished(worker, generation)
    assert main_window._popt_worker is None


def test_saved_no_recommendation_result_loads_for_display_only(
    main_window,
    monkeypatch,
    tmp_path,
):
    """Reopening a negative result must not change live input or settings."""

    result = _no_recommendation_result()
    target = tmp_path / "result.json"
    target.write_text(result.to_json(), encoding="utf-8")
    shown = []
    monkeypatch.setattr(
        main_window, "_show_optimizer_graph", lambda: shown.append(True))

    live_loader = _NoRecommendationLoader()
    live_analysis_result = object()
    main_window._loader = live_loader
    main_window._results = [live_analysis_result]
    main_window._spin_subset.setValue(33)
    main_window._spin_step.setValue(7)
    main_window._spin_search.setValue(40)
    controls_before = (
        main_window._spin_subset.value(),
        main_window._spin_step.value(),
        main_window._spin_search.value(),
    )

    main_window._load_stage2_result_path(target)

    assert isinstance(
        main_window._popt_stage2_result, Stage2NoRecommendationResult)
    assert (
        main_window._popt_stage2_result.to_public_dict()
        == result.to_public_dict()
    )
    assert main_window._stage2_result_current_run is False
    assert main_window._stage3_subset_choice_px is None
    assert main_window._popt_stage2_bundle_dir == tmp_path
    assert main_window._btn_optimizer_graph.isEnabled() is True
    assert not hasattr(main_window, "_btn_apply_row")
    assert shown == [True]
    assert "保存済み" in main_window._popt_status.text()
    assert main_window._loader is live_loader
    assert main_window._results == [live_analysis_result]
    assert controls_before == (
        main_window._spin_subset.value(),
        main_window._spin_step.value(),
        main_window._spin_search.value(),
    )


def test_ordinary_gui_comparison_limit_defaults_to_64(main_window):
    assert main_window._popt_uniform_n.minimum() == 0
    assert main_window._popt_uniform_n.maximum() == 64
    assert main_window._popt_uniform_n.value() == 64


def test_subset_sweep_phase_shows_candidate_counts_without_changing_progress(
    main_window,
    monkeypatch,
):
    worker = SimpleNamespace(isRunning=lambda: False)
    generation = 71
    monkeypatch.setattr(main_window, "_popt_worker", worker)
    main_window._popt_active_generation = generation
    main_window._optimizer_run_scope_dirty = False
    main_window._popt_progress.setRange(0, 10000)
    main_window._popt_progress.setValue(4321)

    # The detail string has the shape Stage12Optimizer emits during the
    # subset-size comparison.
    main_window._on_popt_phase(
        "subset_sweep",
        "subset=17;candidate=7;total=25;search=12;pass=1",
        worker,
        generation,
    )
    assert (
        main_window._popt_status.text()
        == "サブセットサイズを比較中：17 px（7/25）"
    )
    assert "search" not in main_window._popt_status.text()
    assert "段階" not in main_window._popt_status.text()
    assert main_window._popt_progress.value() == 4321

    before = main_window._popt_status.text()
    main_window._on_popt_phase(
        "subset_sweep",
        "subset=19;candidate=8;total=25;search=12;pass=1",
        worker,
        generation - 1,
    )
    assert main_window._popt_status.text() == before
    assert main_window._popt_progress.value() == 4321

    # A stage name the product never emits falls back to the generic text.
    main_window._on_popt_phase(
        "calibration",
        "subset=17;method=parabola;case=25;total=25;name=last",
        worker,
        generation,
    )
    assert main_window._popt_status.text() == "最適化を実行中です。"
    assert main_window._popt_progress.value() == 4321


def test_ordinary_optimizer_controls_explain_staged_scope(main_window):
    assert "サブセット比較で比べるサブセットサイズの間隔" in (
        main_window._popt_subset_step.toolTip())
    assert "全画像を軽量確認" in main_window._popt_uniform_n.toolTip()
    assert "2〜64枚" in main_window._popt_uniform_n.toolTip()
    assert "最大96枚" in main_window._popt_uniform_n.toolTip()
    assert "最大512組" in main_window._popt_uniform_n.toolTip()


def test_optimizer_finish_reenables_ordinary_controls(main_window):
    deleted = []
    worker = SimpleNamespace(deleteLater=lambda: deleted.append(True))
    generation = 7
    main_window._popt_worker = worker
    main_window._popt_active_generation = generation
    main_window._optimizer_run_scope_dirty = False
    main_window._set_popt_running_ui(True)
    assert main_window._popt_subset_min.isEnabled() is False

    main_window._on_popt_finished(worker, generation)

    assert main_window._popt_worker is None
    assert main_window._popt_subset_min.isEnabled() is True
    assert main_window._popt_subset_max.isEnabled() is True
    assert main_window._popt_subset_step.isEnabled() is True
    assert main_window._popt_uniform_n.isEnabled() is True
    assert deleted == [True]


def test_ordinary_optimizer_config_carries_only_the_four_panel_values(
    main_window,
):
    assert all(widget.isEnabled() for widget in (
        main_window._popt_subset_min,
        main_window._popt_subset_max,
        main_window._popt_subset_step,
        main_window._popt_uniform_n,
    ))
    for name in (
        "_popt_chk_fixed", "_popt_chk_gmc", "_popt_chk_adaptive",
        "_popt_chk_seq", "_popt_block_len", "_popt_sigma", "_popt_search",
        "_popt_resolution_tolerance",
    ):
        assert not hasattr(main_window, name), name

    main_window._popt_subset_min.setValue(11)
    main_window._popt_subset_max.setValue(31)
    main_window._popt_subset_step.setValue(4)
    main_window._popt_uniform_n.setValue(16)

    assert main_window._build_practical_opt_config() == SubsetComparisonSettings(
        subset_min=11, subset_max=31, subset_step=4, uniform_n_frames=16)
