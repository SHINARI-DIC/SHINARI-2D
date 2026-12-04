"""Test subset-comparison GUI workflows with synthetic DIC results.

The subset comparison surveys subset sizes before evaluating the selected
candidate across the recording (Stage 2). Tests cover worker sequencing,
cancellation, report loading, and separation from analysis settings.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from src.core.optimizer_stage2_full_recording import (
    ValidPointCandidate,
    select_valid_point_plateau,
)
from src.core.optimizer_stage12_settings import SubsetComparisonSettings
from src.core.simple_optimizer_stage2 import (
    Stage2CandidateEvidence,
    Stage2ModeSummary,
    Stage2SimpleOptimizationCancelled,
    Stage2SimpleOptimizationResult,
)
from src.gui.app_window import (
    _PracticalOptWorker,
    _workspace_output_path,
)
from src.gui.optimizer_progress import PROGRESS_MAXIMUM
from src.i18n import tr


class _Loader:
    def __init__(self, frame_count: int = 12) -> None:
        self._frame_count = frame_count
        self.closed = False

    def total_frames(self) -> int:
        return self._frame_count

    def close(self) -> None:
        self.closed = True


class _DispatchWorker:
    """Identity-only worker used by MainWindow's generation guard."""

    def __init__(self) -> None:
        self.deleted = False

    def deleteLater(self) -> None:
        self.deleted = True


def _saved_stage2_result() -> Stage2SimpleOptimizationResult:
    ratios = {7: 0.995, 9: 0.998, 11: 0.999}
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
            search_resolution_reason="fixture",
        )
        for size, ratio in ratios.items()
    )
    quantiles = {
        "finite_count": 3,
        "median": 0.2,
        "p95": 0.4,
        "maximum": 0.5,
    }

    def summary(mode: str) -> Stage2ModeSummary:
        return Stage2ModeSummary(
            mode=mode,
            classification="local",
            classification_reason="fixture",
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

    return Stage2SimpleOptimizationResult(
        source_path="C:/historical/input.tif",
        source_mode="multipage_tif",
        analysis_start=0,
        analysis_end=4,
        analysis_step=1,
        frame_count=4,
        roi_xywh=None,
        selected_subset_size_px=7,
        comparison_step_size_px=20,
        search_range_px=18,
        candidates=candidates,
        plateau_selection=selection,
        fixed_reference=summary("fixed"),
        adjacent_reference=summary("adjacent"),
        union_resolved_pair_count=3,
        union_resolved_pair_fraction=1.0,
        maximum_consecutive_both_unresolved_pairs=0,
        observed_active_deformation_classes=("local",),
        reference_mode_interpretation="reference_consistent",
        technical_complete=True,
        scientific_usable_for_stage3_design=True,
        step2_passed=True,
        preliminary_elapsed_seconds=1.25,
        full_recording_elapsed_seconds=2.5,
    )


def test_ordinary_worker_emits_full_stage2_only_after_preliminary(
    app,
    monkeypatch,
):
    """The ordinary GUI route must complete both stages before publishing."""

    from src.core import optimizer_stage12, simple_optimizer_stage2

    preliminary = object()
    full_result = object()
    pipeline_events = []
    full_call = {}

    class _FakeStage12Optimizer:
        pattern_mig = 42.0
        input_invalid_ratio = 0.0
        motion_warning = ""

        def __init__(self, loader, roi, config, **kwargs):
            full_call.update(
                preliminary_loader=loader,
                preliminary_roi=roi,
                preliminary_config=config,
                preliminary_kwargs=kwargs,
            )

        def run(self):
            pipeline_events.append("preliminary-complete")
            return preliminary

    def _fake_full_recording(loader, roi, report, **kwargs):
        pipeline_events.append("full-recording-start")
        assert report is preliminary
        assert pipeline_events == [
            "preliminary-complete",
            "full-recording-start",
        ]
        full_call.update(
            full_loader=loader,
            full_roi=roi,
            full_report=report,
            full_kwargs=kwargs,
        )
        kwargs["phase_cb"]("full_recording", "fixture")
        kwargs["progress_cb"](1, 2)
        assert kwargs["cancel_cb"]() is False
        pipeline_events.append("full-recording-complete")
        return full_result

    monkeypatch.setattr(
        optimizer_stage12, "Stage12Optimizer", _FakeStage12Optimizer)
    monkeypatch.setattr(
        simple_optimizer_stage2,
        "stage12_candidate_evidence",
        lambda _report: ((), SimpleNamespace(selected_subset=7)),
    )
    monkeypatch.setattr(
        simple_optimizer_stage2,
        "run_stage2_full_recording",
        _fake_full_recording,
    )

    loader = _Loader()
    worker = _PracticalOptWorker(
        loader,
        (1, 2, 30, 40),
        SubsetComparisonSettings(),
    )
    published = []
    done = []
    errors = []
    worker.staged_report.connect(
        lambda value: published.append(("preliminary", value)))
    worker.stage2_full_result.connect(
        lambda value: published.append(("full", value)))
    worker.done.connect(lambda: done.append(True))
    worker.error.connect(errors.append)

    worker.run()

    assert pipeline_events == [
        "preliminary-complete",
        "full-recording-start",
        "full-recording-complete",
    ]
    assert published == [
        ("preliminary", preliminary),
        ("full", full_result),
    ]
    assert full_call["preliminary_loader"] is loader
    assert full_call["full_loader"] is loader
    assert full_call["full_report"] is preliminary
    assert full_call["full_kwargs"]["worker_threads"] == 8
    assert done == [True]
    assert errors == []
    assert loader.closed is True


def test_cancelled_full_recording_emits_no_authoritative_stage2_result(
    app,
    monkeypatch,
):
    """A cancellation after the preliminary survey publishes no report or Stage 2 result."""

    from src.core import optimizer_stage12, simple_optimizer_stage2

    preliminary = object()
    holder = {}

    class _FakeStage12Optimizer:
        pattern_mig = 42.0
        input_invalid_ratio = 0.0
        motion_warning = ""

        def __init__(self, *_args, **_kwargs):
            pass

        def run(self):
            return preliminary

    def _cancel_during_full_recording(
        _loader, _roi, report, **kwargs,
    ):
        assert report is preliminary
        assert kwargs["cancel_cb"]() is False
        holder["worker"].stop()
        assert kwargs["cancel_cb"]() is True
        raise Stage2SimpleOptimizationCancelled("cancelled by test")

    monkeypatch.setattr(
        optimizer_stage12, "Stage12Optimizer", _FakeStage12Optimizer)
    monkeypatch.setattr(
        simple_optimizer_stage2,
        "stage12_candidate_evidence",
        lambda _report: ((), SimpleNamespace(selected_subset=7)),
    )
    monkeypatch.setattr(
        simple_optimizer_stage2,
        "run_stage2_full_recording",
        _cancel_during_full_recording,
    )

    loader = _Loader()
    worker = _PracticalOptWorker(
        loader,
        None,
        SubsetComparisonSettings(),
    )
    holder["worker"] = worker
    preliminary_reports = []
    authoritative_results = []
    done = []
    errors = []
    worker.staged_report.connect(preliminary_reports.append)
    worker.stage2_full_result.connect(authoritative_results.append)
    worker.done.connect(lambda: done.append(True))
    worker.error.connect(errors.append)

    worker.run()

    # The preliminary object is deliberately withheld too: after cancellation
    # the GUI receives only a terminal empty result, never a report that could
    # be mistaken for a completed quick optimization.
    assert preliminary_reports == []
    assert authoritative_results == []
    assert done == [True]
    assert errors == []
    assert loader.closed is True


def test_stop_after_full_recording_returns_still_emits_no_authoritative_result(
    app,
    monkeypatch,
):
    """A stop between the core's return and the Qt signals discards the result."""

    from src.core import optimizer_stage12, simple_optimizer_stage2

    preliminary = object()
    full_result = _saved_stage2_result()
    holder = {}

    class _FakeStage12Optimizer:
        pattern_mig = 42.0
        input_invalid_ratio = 0.0
        motion_warning = ""

        def __init__(self, *_args, **_kwargs):
            pass

        def run(self):
            return preliminary

    def _return_then_stop(_loader, _roi, report, **_kwargs):
        assert report is preliminary
        # Reproduce the narrow boundary after the core has built a complete
        # result but before the worker emits its Qt signals. The test calls run()
        # directly and does not simulate concurrent signal delivery.
        holder["worker"].stop()
        return full_result

    monkeypatch.setattr(
        optimizer_stage12, "Stage12Optimizer", _FakeStage12Optimizer)
    monkeypatch.setattr(
        simple_optimizer_stage2,
        "stage12_candidate_evidence",
        lambda _report: ((), SimpleNamespace(selected_subset=7)),
    )
    monkeypatch.setattr(
        simple_optimizer_stage2,
        "run_stage2_full_recording",
        _return_then_stop,
    )

    loader = _Loader()
    worker = _PracticalOptWorker(
        loader,
        None,
        SubsetComparisonSettings(),
    )
    holder["worker"] = worker
    preliminary_reports = []
    authoritative_results = []
    done = []
    errors = []
    worker.staged_report.connect(preliminary_reports.append)
    worker.stage2_full_result.connect(authoritative_results.append)
    worker.done.connect(lambda: done.append(True))
    worker.error.connect(errors.append)

    worker.run()

    assert preliminary_reports == []
    assert authoritative_results == []
    assert done == [True]
    assert errors == []
    assert loader.closed is True


def test_worker_keeps_checkpoint_root_lexical_for_redirect_rejection(
    app,
    monkeypatch,
    tmp_path: Path,
):
    """The GUI must not resolve a link before the checkpoint store inspects it."""

    checkpoint_root = tmp_path / "resume"
    original_resolve = Path.resolve

    def guarded_resolve(self, *args, **kwargs):
        if self == checkpoint_root:
            pytest.fail(
                "the worker resolved checkpoint_root before redirect validation")
        return original_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", guarded_resolve)
    worker = _PracticalOptWorker(
        _Loader(),
        None,
        SubsetComparisonSettings(),
        checkpoint_root=checkpoint_root,
    )

    assert worker._stage2_checkpoint_root == checkpoint_root


def test_workspace_output_path_rejects_redirecting_component(
    monkeypatch,
    tmp_path: Path,
):
    """Automatic outputs must not cross a link or Windows junction."""

    redirect = tmp_path / "output"
    external = tmp_path / "external"
    external.mkdir()
    try:
        redirect.symlink_to(external, target_is_directory=True)
    except OSError:
        redirect.mkdir()
        original_is_junction = getattr(Path, "is_junction", None)

        def fake_is_junction(self):
            if self == redirect:
                return True
            return bool(
                callable(original_is_junction)
                and original_is_junction(self)
            )

        monkeypatch.setattr(Path, "is_junction", fake_is_junction)

    with pytest.raises(OSError, match="link or junction"):
        _workspace_output_path(tmp_path, "output", "stage2")

    assert list(external.iterdir()) == []


def _make_directory_link(link: Path, target: Path) -> bool:
    """Create a temporary symlink/junction without requiring Developer Mode."""
    try:
        link.symlink_to(target, target_is_directory=True)
        return True
    except OSError:
        if os.name != "nt":
            return False
    powershell = shutil.which("powershell")
    if powershell is None:
        return False
    completed = subprocess.run(
        [
            powershell,
            "-NoProfile",
            "-Command",
            "New-Item -ItemType Junction -Path $env:LINK_PATH "
            "-Target $env:TARGET_PATH | Out-Null",
        ],
        capture_output=True,
        timeout=15,
        check=False,
        env={**os.environ, "LINK_PATH": str(link), "TARGET_PATH": str(target)},
    )
    return completed.returncode == 0 and link.exists()


def test_resume_record_root_raises_oserror_only_for_a_link_or_junction(
    tmp_path: Path,
):
    """Pin the premise of the resume-record error dialog.

    The dialog shown when the simple optimizer cannot build its resume-record
    folder says the path "contains a link or junction".  That wording is only
    true while ``_workspace_output_path`` raises ``OSError`` for nothing but a
    symbolic link or junction on the path below ``output``.
    """

    parts = ("output", "simple_optimizer", "resume")

    # An ordinary folder gives the resume root, whether or not it exists yet.
    plain_root = tmp_path / "plain_root"
    plain_root.mkdir()
    expected = plain_root.joinpath(*parts)
    assert _workspace_output_path(plain_root, *parts) == expected
    expected.mkdir(parents=True)
    assert _workspace_output_path(plain_root, *parts) == expected

    # A directory link or junction anywhere on the path below the root raises.
    external = tmp_path / "external"
    external.mkdir()
    for index, link_depth in enumerate((1, 2, 3)):
        root = tmp_path / f"linked_root_{index}"
        root.mkdir()
        link = root.joinpath(*parts[:link_depth])
        link.parent.mkdir(parents=True, exist_ok=True)
        if not _make_directory_link(link, external):
            pytest.skip("directory symlink/junction is unavailable")
        if not link.is_symlink() and not callable(
                getattr(Path, "is_junction", None)):
            pytest.skip("junction detection needs Path.is_junction")

        with pytest.raises(OSError, match="link or junction"):
            _workspace_output_path(root, *parts)

    assert list(external.iterdir()) == []


@pytest.mark.parametrize(
    ("provisional", "status"),
    [(False, "推奨 13×13px"), (True, "暫定の推奨 13×13px")],
)
def test_main_window_opens_stage2_report_and_has_no_apply_action_after_finish(
    main_window,
    monkeypatch,
    tmp_path: Path,
    provisional,
    status,
):
    """Completed Stage 2 opens its report; the removed Apply button does not exist."""

    from src.gui import simple_optimizer_report_dialog

    result = SimpleNamespace(
        step2_passed=True,
        selected_subset_size_px=13,
        search_range_px=53,
        frame_count=10_001,
    )
    report_instances = []

    class _FakeStage2ReportDialog:
        def __init__(self, parent=None):
            self.parent = parent
            self.result_calls = []
            self.shown = 0
            self.raised = 0
            self.activated = 0
            self.hidden = 0
            report_instances.append(self)

        def set_result(self, value, *, bundle_dir=None):
            self.result_calls.append((value, bundle_dir))

        def show(self):
            self.shown += 1

        def raise_(self):
            self.raised += 1

        def activateWindow(self):
            self.activated += 1

        def hide(self):
            self.hidden += 1

    monkeypatch.setattr(
        simple_optimizer_report_dialog,
        "SimpleOptimizerReportDialog",
        _FakeStage2ReportDialog,
    )
    monkeypatch.setattr(
        simple_optimizer_report_dialog,
        "is_provisional_recommendation",
        lambda _result: provisional,
    )

    generation = main_window._popt_generation_counter + 1
    worker = _DispatchWorker()
    main_window._popt_generation_counter = generation
    main_window._popt_active_generation = generation
    main_window._popt_worker = worker
    main_window._optimizer_run_scope_dirty = False
    main_window._popt_cancel_requested = False
    main_window._popt_staged_report = SimpleNamespace(
        subset_results=(SimpleNamespace(subset_size=13),),
    )
    main_window._popt_stage2_result = result
    main_window._popt_stage2_bundle_dir = tmp_path

    main_window._on_popt_done(worker, generation)

    assert status in main_window._popt_status.text()
    assert len(report_instances) == 1
    dialog = report_instances[0]
    assert dialog.parent is main_window
    assert dialog.result_calls == [(result, tmp_path)]
    assert (dialog.shown, dialog.raised, dialog.activated) == (1, 1, 1)
    assert not hasattr(main_window, "_optimizer_results_dialog")
    assert not hasattr(main_window, "_btn_apply_row")

    # Invoke the separate finished handler to check that terminal cleanup
    # adds no Apply action. This does not exercise queued event delivery.
    main_window._on_popt_finished(worker, generation)

    assert worker.deleted is True
    assert main_window._popt_worker is None
    assert not hasattr(main_window, "_btn_apply_row")


def test_main_window_does_not_recommend_selected_subset_after_stage2_failure(
    main_window,
    monkeypatch,
):
    """A representative-frame choice is not a recommendation after full-image failure."""

    from src.gui import theme

    result = SimpleNamespace(
        step2_passed=False,
        selected_subset_size_px=13,
        search_range_px=53,
        frame_count=10_001,
    )
    graph_calls = []
    monkeypatch.setattr(
        main_window,
        "_show_optimizer_graph",
        lambda: graph_calls.append(True),
    )

    generation = main_window._popt_generation_counter + 1
    worker = _DispatchWorker()
    main_window._popt_generation_counter = generation
    main_window._popt_active_generation = generation
    main_window._popt_worker = worker
    main_window._optimizer_run_scope_dirty = False
    main_window._popt_cancel_requested = False
    main_window._popt_staged_report = SimpleNamespace(
        subset_results=(SimpleNamespace(subset_size=13),),
    )
    main_window._popt_stage2_result = result

    main_window._on_popt_done(worker, generation)
    main_window._on_popt_finished(worker, generation)

    status_lines = main_window._popt_status.text().splitlines()
    assert len(status_lines) <= 2
    assert "全画像確認に合格しなかったため、今回は推奨なしです。" in status_lines
    assert (
        "代表画像で選んだ候補を含め、結果画面で確認してください。"
        in status_lines
    )
    assert "推奨 13" not in main_window._popt_status.text()
    assert theme.c("status_warn") in main_window._popt_status.styleSheet()
    assert main_window._btn_optimizer_graph.isEnabled() is True
    assert not hasattr(main_window, "_btn_apply_row")
    assert graph_calls == [True]
    assert worker.deleted is True


def test_saved_stage2_result_menu_is_explicit_and_separate_from_presets(
    main_window,
    monkeypatch,
):
    """A result JSON has an explicit entry instead of borrowing preset loading."""

    from PySide6.QtGui import QAction

    actions = tuple(main_window.findChildren(QAction))
    labels = tuple(action.text() for action in actions)
    assert tr("保存済みサブセット比較を開く(&R)…") in labels
    assert tr("プリセット読込(&L)") in labels

    from src.gui import app_window as app_window_module
    chooser_calls = []
    monkeypatch.setattr(
        app_window_module.QFileDialog,
        "getOpenFileName",
        lambda *_args: (chooser_calls.append(True) or ("", "")),
    )
    next(
        action for action in actions
        if action.text() == tr("保存済みサブセット比較を開く(&R)…")
    ).trigger()
    assert chooser_calls == [True]


def test_valid_saved_stage2_result_replaces_only_the_read_only_result_view(
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    """Validation completes before a historical result enters GUI state."""

    loaded = _saved_stage2_result()
    target = tmp_path / "result.json"
    target.write_text(loaded.to_json(), encoding="utf-8")
    shown = []
    monkeypatch.setattr(
        main_window, "_show_optimizer_graph", lambda: shown.append(True))

    loader = _Loader()
    analysis_result = object()
    main_window._loader = loader
    main_window._results = [analysis_result]
    controls_before = (
        main_window._combo_method.currentData(),
        main_window._spin_subset.value(),
        main_window._spin_step.value(),
        main_window._spin_search.value(),
    )
    main_window._popt_stage2_result = object()
    main_window._popt_stage2_bundle_dir = tmp_path / "old"
    main_window._popt_staged_report = object()

    main_window._load_stage2_result_path(target)

    assert isinstance(
        main_window._popt_stage2_result, Stage2SimpleOptimizationResult)
    assert (
        main_window._popt_stage2_result.to_public_dict()
        == loaded.to_public_dict()
    )
    assert main_window._popt_stage2_bundle_dir == tmp_path
    assert main_window._popt_staged_report is None
    assert main_window._btn_optimizer_graph.isEnabled()
    assert not hasattr(main_window, "_btn_apply_row")
    assert shown == [True]
    assert "保存済み" in main_window._popt_status.text() or (
        "saved" in main_window._popt_status.text().lower())

    # Reopening a report is not permission to load the path named inside that
    # report, replace current analysis arrays, or change any analysis control.
    assert main_window._loader is loader
    assert main_window._results == [analysis_result]
    assert controls_before == (
        main_window._combo_method.currentData(),
        main_window._spin_subset.value(),
        main_window._spin_step.value(),
        main_window._spin_search.value(),
    )


def test_dropped_saved_stage2_result_uses_result_loader_without_applying_preset(
    app,
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    """A result JSON drop must never be interpreted as analysis settings."""

    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent

    loaded = _saved_stage2_result()
    target = tmp_path / "result.json"
    target.write_text(loaded.to_json(), encoding="utf-8")

    # Non-default settings expose unintended changes if numeric report fields
    # are interpreted as preset values.
    main_window._spin_subset.setValue(33)
    main_window._spin_step.setValue(7)
    main_window._spin_search.setValue(40)
    controls_before = (
        main_window._combo_method.currentData(),
        main_window._spin_subset.value(),
        main_window._spin_step.value(),
        main_window._spin_search.value(),
    )
    monkeypatch.setattr(main_window, "_show_optimizer_graph", lambda: None)
    monkeypatch.setattr(
        main_window,
        "_load_preset_path",
        lambda _path: pytest.fail(
            "a Stage 2 result drop must not enter preset loading"),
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

    assert isinstance(
        main_window._popt_stage2_result, Stage2SimpleOptimizationResult)
    assert (
        main_window._popt_stage2_result.to_public_dict()
        == loaded.to_public_dict()
    )
    assert controls_before == (
        main_window._combo_method.currentData(),
        main_window._spin_subset.value(),
        main_window._spin_step.value(),
        main_window._spin_search.value(),
    )
    assert not hasattr(main_window, "_btn_apply_row")


@pytest.mark.parametrize(
    "schema_value",
    (
        "shinari/simple-optimizer-stage2-result/999",
        None,
    ),
)
def test_dropped_unknown_or_damaged_stage2_json_never_applies_preset_defaults(
    app,
    main_window,
    monkeypatch,
    tmp_path: Path,
    schema_value,
):
    """The tested unsupported schemas reach the display-only result loader."""

    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from src.gui import app_window as app_window_module

    payload = json.loads(_saved_stage2_result().to_json())
    payload["schema"] = schema_value
    target = tmp_path / "damaged_stage2.json"
    target.write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    main_window._spin_subset.setValue(33)
    main_window._spin_step.setValue(7)
    main_window._spin_search.setValue(40)
    controls_before = (
        main_window._combo_method.currentData(),
        main_window._spin_subset.value(),
        main_window._spin_step.value(),
        main_window._spin_search.value(),
    )
    old_result = object()
    old_bundle = tmp_path / "old"
    main_window._popt_stage2_result = old_result
    main_window._popt_stage2_bundle_dir = old_bundle
    critical_messages = []
    monkeypatch.setattr(
        app_window_module.QMessageBox,
        "critical",
        lambda *args: critical_messages.append(args),
    )
    monkeypatch.setattr(
        main_window,
        "_load_preset_path",
        lambda _path: pytest.fail(
            "Stage-2-shaped JSON must never enter preset loading"),
    )
    monkeypatch.setattr(
        main_window,
        "_show_optimizer_graph",
        lambda: pytest.fail("a rejected saved result must not be displayed"),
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

    assert main_window._popt_stage2_result is old_result
    assert main_window._popt_stage2_bundle_dir == old_bundle
    assert controls_before == (
        main_window._combo_method.currentData(),
        main_window._spin_subset.value(),
        main_window._spin_step.value(),
        main_window._spin_search.value(),
    )
    assert len(critical_messages) == 1
    assert critical_messages[0][1] == tr("サブセット比較の読込失敗")


def test_oversized_stage2_json_is_rejected_without_preset_state_pollution(
    app,
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    """An over-limit result must be rejected before preset interpretation."""

    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from src.gui import app_window as app_window_module

    target = tmp_path / "oversized_stage2.json"
    target.write_text(
        json.dumps({
            "schema": "shinari/simple-optimizer-stage2-result/2",
            "padding": "x" * (16 * 1024 * 1024),
        }),
        encoding="utf-8",
    )

    main_window._spin_subset.setValue(33)
    main_window._spin_step.setValue(7)
    main_window._spin_search.setValue(40)
    controls_before = (
        main_window._spin_subset.value(),
        main_window._spin_step.value(),
        main_window._spin_search.value(),
    )
    old_result = object()
    main_window._popt_stage2_result = old_result
    critical_messages = []
    monkeypatch.setattr(
        app_window_module.QMessageBox,
        "critical",
        lambda *args: critical_messages.append(args),
    )
    monkeypatch.setattr(
        main_window,
        "_load_preset_path",
        lambda _path: pytest.fail(
            "oversized Stage 2 JSON must never enter preset loading"),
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

    assert main_window._popt_stage2_result is old_result
    assert controls_before == (
        main_window._spin_subset.value(),
        main_window._spin_step.value(),
        main_window._spin_search.value(),
    )
    assert len(critical_messages) == 1


@pytest.mark.parametrize(
    "payload",
    (
        {"selected_subset_size_px": 21},
        {"fixed_reference": {}, "adjacent_reference": {}},
    ),
)
def test_sparse_damaged_stage2_json_never_enters_preset_loading(
    app,
    main_window,
    monkeypatch,
    tmp_path: Path,
    payload,
):
    """Even one Stage-2-only key is enough to choose the strict result loader."""

    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from src.gui import app_window as app_window_module

    target = tmp_path / "sparse_damaged_stage2.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    critical_messages = []
    monkeypatch.setattr(
        app_window_module.QMessageBox,
        "critical",
        lambda *args: critical_messages.append(args),
    )
    monkeypatch.setattr(
        main_window,
        "_load_preset_path",
        lambda _path: pytest.fail(
            "Stage-2-only keys must never enter preset loading"),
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

    assert len(critical_messages) == 1


def test_cancelled_queued_stage2_payload_is_never_archived_or_retained(
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    """Completion handlers reject the tested payloads after Stop is requested."""

    from src.gui import simple_optimizer_report_dialog

    worker = _DispatchWorker()
    generation = main_window._popt_generation_counter + 1
    main_window._popt_generation_counter = generation
    main_window._popt_active_generation = generation
    main_window._popt_worker = worker
    main_window._optimizer_run_scope_dirty = False
    main_window._popt_cancel_requested = True
    main_window._popt_stage2_result = None
    main_window._popt_stage2_bundle_dir = None
    monkeypatch.setattr(
        simple_optimizer_report_dialog,
        "write_stage2_result_bundle",
        lambda *_args, **_kwargs: pytest.fail(
            "a queued result received after Stop must not be archived"),
    )

    try:
        main_window._on_popt_stage2_full_result(
            _saved_stage2_result(), worker, generation)
        assert main_window._popt_stage2_result is None
        assert main_window._popt_stage2_bundle_dir is None

        # Also protect against a payload accepted just before the Stop event;
        # the done handler then discards it.
        main_window._popt_stage2_result = _saved_stage2_result()
        main_window._popt_stage2_bundle_dir = tmp_path / "accepted-before-stop"
        main_window._btn_optimizer_graph.setEnabled(True)
        main_window._on_popt_done(worker, generation)

        assert main_window._popt_stage2_result is None
        assert main_window._popt_stage2_bundle_dir is None
        assert not main_window._btn_optimizer_graph.isEnabled()
        assert not hasattr(main_window, "_btn_apply_row")
    finally:
        main_window._popt_worker = None
        main_window._popt_active_generation = None
        main_window._popt_cancel_requested = False


def test_changing_conditions_keeps_saved_report_available(
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    """An ordinary field edit must not discard a loaded comparison report."""

    target = tmp_path / "result.json"
    target.write_text(_saved_stage2_result().to_json(), encoding="utf-8")
    monkeypatch.setattr(main_window, "_show_optimizer_graph", lambda: None)

    main_window._load_stage2_result_path(target)
    assert main_window._popt_stage2_result is not None
    assert "保存済み" in main_window._popt_status.text()

    old_value = main_window._popt_subset_min.value()
    replacement = (
        old_value + main_window._popt_subset_min.singleStep()
        if old_value < main_window._popt_subset_min.maximum()
        else old_value - main_window._popt_subset_min.singleStep()
    )
    main_window._popt_subset_min.setValue(replacement)

    assert main_window._popt_stage2_result is not None
    assert main_window._btn_optimizer_graph.isEnabled() is True
    assert not hasattr(main_window, "_btn_apply_row")
    assert "計算時から条件が変更されています" in main_window._popt_status.text()


def test_optimizer_restart_and_stop_replace_completed_status_colors(
    main_window,
    monkeypatch,
):
    """Starting and stopping must not retain a previous green success color."""

    from src.gui import app_window as app_window_module
    from src.gui import theme

    class _Signal:
        def connect(self, _slot):
            pass

    class _RangedLoader:
        def total_frames(self):
            return 12

        def raw_total_frames(self):
            return 12

        def with_range(self, **_kwargs):
            return self

        def close(self):
            pass

    class _Worker:
        def __init__(self, *_args, **_kwargs):
            self.running = True
            self.stopped = False
            for name in (
                "progress",
                "result_row",
                "done",
                "mig",
                "diagnostics",
                "run_start_fingerprints",
                "run_scope_fingerprint",
                "run_contract",
                "phase",
                "staged_report",
                "stage2_full_result",
                "stage2_no_recommendation_result",
                "error",
                "finished",
            ):
                setattr(self, name, _Signal())

        def isRunning(self):
            return self.running

        def start(self):
            pass

        def stop(self):
            self.stopped = True

    previous_loader = main_window._loader
    loader = _RangedLoader()
    main_window._loader = loader
    monkeypatch.setattr(app_window_module, "_PracticalOptWorker", _Worker)

    # Reproduce a rerun after a successful result left the status green.
    main_window._popt_status.setStyleSheet(
        f"color: {theme.c('status_ok_bright')}; font-size: 11px;")
    main_window._popt_overall_progress.complete()
    main_window._popt_progress.setRange(0, PROGRESS_MAXIMUM)
    main_window._popt_progress.setValue(PROGRESS_MAXIMUM)
    try:
        main_window._toggle_practical_opt()
        worker = main_window._popt_worker
        assert isinstance(worker, _Worker)
        assert main_window._popt_overall_progress.value == 0
        assert main_window._popt_progress.minimum() == 0
        assert main_window._popt_progress.maximum() == 0
        assert theme.c("text_muted") in main_window._popt_status.styleSheet()
        assert theme.c("status_ok_bright") not in (
            main_window._popt_status.styleSheet())

        main_window._toggle_practical_opt()
        assert worker.stopped is True
        assert "停止中" in main_window._popt_status.text()
        assert theme.c("status_warn") in main_window._popt_status.styleSheet()
    finally:
        main_window._popt_worker = None
        main_window._popt_active_generation = None
        main_window._optimizer_scope_recheck_descriptor = None
        main_window._set_popt_running_ui(False)
        main_window._loader = previous_loader


def test_full_recording_status_keeps_resumed_pair_and_chunk_counts(
    main_window,
):
    """The resumed work count remains visible after full analysis starts."""

    worker = _DispatchWorker()
    generation = main_window._popt_generation_counter + 1
    main_window._popt_generation_counter = generation
    main_window._popt_active_generation = generation
    main_window._popt_worker = worker
    main_window._optimizer_run_scope_dirty = False

    try:
        main_window._on_popt_phase(
            "checkpoint_resume", "pairs=128;chunks=2", worker, generation)
        main_window._on_popt_phase(
            "full_recording", "pairs=128;total=511", worker, generation)
        main_window._on_popt_progress(129, 511, worker, generation)

        status = main_window._popt_status.text()
        assert "全画像" in status
        assert "保存済みの 128 画像組" in status
        assert "2区間" in status
        assert "再利用" in status
        assert "129/511" in status
    finally:
        main_window._popt_worker = None
        main_window._popt_active_generation = None


def test_staged_progress_does_not_restart_at_phase_boundary(main_window):
    """A local 100% -> 0% transition remains one increasing GUI progress bar."""

    worker = _DispatchWorker()
    generation = main_window._popt_generation_counter + 1
    main_window._popt_generation_counter = generation
    main_window._popt_active_generation = generation
    main_window._popt_worker = worker
    main_window._optimizer_run_scope_dirty = False
    main_window._popt_progress_mode = "staged"
    main_window._popt_progress_stage = "preliminary"
    main_window._popt_overall_progress.reset()

    try:
        displayed = []
        main_window._on_popt_progress(0, 10_000, worker, generation)
        displayed.append(main_window._popt_progress.value())
        main_window._on_popt_progress(10_000, 10_000, worker, generation)
        displayed.append(main_window._popt_progress.value())

        main_window._on_popt_phase(
            "full_recording", "pairs=0;total=200", worker, generation)
        main_window._on_popt_progress(0, 200, worker, generation)
        displayed.append(main_window._popt_progress.value())
        main_window._on_popt_progress(1, 200, worker, generation)
        displayed.append(main_window._popt_progress.value())
        main_window._on_popt_progress(200, 200, worker, generation)
        displayed.append(main_window._popt_progress.value())

        assert displayed == sorted(displayed)
        assert displayed[-1] > displayed[0]
        assert all(0 <= value < PROGRESS_MAXIMUM for value in displayed)
        assert main_window._popt_progress.maximum() == PROGRESS_MAXIMUM

        main_window._complete_popt_progress()
        assert main_window._popt_progress.value() == PROGRESS_MAXIMUM
    finally:
        main_window._popt_worker = None
        main_window._popt_active_generation = None
        main_window._popt_progress_mode = ""
        main_window._popt_progress_stage = ""


def test_invalid_saved_stage2_result_keeps_checked_result_state(
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    """A parser rejection preserves the result fields and controls checked below."""

    target = tmp_path / "broken.json"
    target.write_text("broken fixture", encoding="utf-8")

    messages = []
    from src.gui import app_window as app_window_module
    monkeypatch.setattr(
        app_window_module.QMessageBox,
        "critical",
        lambda *args: messages.append(args),
    )
    monkeypatch.setattr(
        main_window,
        "_show_optimizer_graph",
        lambda: pytest.fail("an invalid saved result must not be displayed"),
    )

    old_result = object()
    old_bundle = tmp_path / "old"
    old_staged = object()
    main_window._popt_stage2_result = old_result
    main_window._popt_stage2_bundle_dir = old_bundle
    main_window._popt_staged_report = old_staged
    main_window._btn_optimizer_graph.setEnabled(True)

    main_window._load_stage2_result_path(target)

    assert main_window._popt_stage2_result is old_result
    assert main_window._popt_stage2_bundle_dir == old_bundle
    assert main_window._popt_staged_report is old_staged
    assert main_window._btn_optimizer_graph.isEnabled()
    assert len(messages) == 1
    assert messages[0][1] == tr("サブセット比較の読込失敗")


def test_saved_stage2_result_size_limit_and_busy_state_fail_closed(
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    """Oversized input and active work are rejected without invoking the parser."""

    from src.gui import app_window as app_window_module

    target = tmp_path / "too_large.json"
    target.write_bytes(b"12345")
    monkeypatch.setattr(app_window_module, "_MAX_STAGE2_RESULT_JSON_BYTES", 4)
    from src.core import simple_optimizer_stage2
    monkeypatch.setattr(
        simple_optimizer_stage2,
        "load_stage2_comparison_result",
        lambda *_args: pytest.fail("an oversized file must not reach the result loader"),
    )
    messages = []
    monkeypatch.setattr(
        app_window_module.QMessageBox,
        "critical",
        lambda *args: messages.append(args),
    )
    old_result = object()
    main_window._popt_stage2_result = old_result

    main_window._load_stage2_result_path(target)

    assert main_window._popt_stage2_result is old_result
    assert len(messages) == 1

    # The public menu route must not even open a chooser while another worker
    # still owns its terminal dispatch window.
    chooser_calls = []
    monkeypatch.setattr(
        app_window_module.QFileDialog,
        "getOpenFileName",
        lambda *_args: chooser_calls.append(True),
    )
    main_window._popt_worker = object()
    try:
        main_window._load_stage2_result()
    finally:
        main_window._popt_worker = None
    assert chooser_calls == []
    assert main_window._popt_stage2_result is old_result


def test_legacy_stage2_result_view_preserves_scientific_data_and_file(
    main_window,
    monkeypatch,
    tmp_path: Path,
):
    """Opening an old numerical result must not recalculate or rewrite it."""

    from src.core import dic_engine as dic_engine_module
    from src.core import simple_optimizer_stage2 as stage2_module
    from src.gui import app_window as app_window_module

    legacy = dataclasses.replace(
        _saved_stage2_result(),
        calculation_contract_version="stage2-full-recording/3",
    )
    expected = legacy.to_public_dict()
    assert expected["schema"] == "shinari/simple-optimizer-stage2-result/2"
    assert expected["calculation_contract_version"] == "stage2-full-recording/3"
    target = tmp_path / "legacy_result.json"
    target.write_text(legacy.to_json(), encoding="utf-8")
    saved_hash = hashlib.sha256(target.read_bytes()).hexdigest()
    assert json.loads(target.read_text("utf-8")) == expected

    def no_calculation(*_args, **_kwargs):
        pytest.fail("opening a saved result must not start or run DIC")

    for module in (dic_engine_module, stage2_module, app_window_module):
        monkeypatch.setattr(module, "DICEngine", no_calculation)
    monkeypatch.setattr(main_window, "_start_dic_analysis", no_calculation)
    monkeypatch.setattr(
        app_window_module.QMessageBox, "critical",
        lambda *_args, **_kwargs: pytest.fail("valid legacy JSON must load"),
    )
    shown = []
    monkeypatch.setattr(
        main_window, "_show_optimizer_graph", lambda: shown.append(True))

    main_window._spin_subset.setValue(33)
    main_window._spin_step.setValue(7)
    main_window._spin_search.setValue(40)
    loader = _Loader()
    analysis_result = object()
    main_window._loader = loader
    main_window._results = [analysis_result]
    params_before = dataclasses.asdict(main_window._build_current_params())
    main_window._popt_stage2_result = object()
    main_window._popt_stage2_bundle_dir = tmp_path / "old"
    main_window._popt_staged_report = object()
    main_window._stage2_result_current_run = True

    main_window._load_stage2_result_path(target)

    actual = main_window._popt_stage2_result
    assert isinstance(actual, Stage2SimpleOptimizationResult)
    assert actual.to_public_dict() == expected
    assert actual.calculation_contract_version == "stage2-full-recording/3"
    assert hashlib.sha256(target.read_bytes()).hexdigest() == saved_hash
    assert main_window._loader is loader
    assert loader.closed is False
    assert main_window._results == [analysis_result]
    assert dataclasses.asdict(main_window._build_current_params()) == params_before
    assert main_window._stage2_result_current_run is False
    assert main_window._popt_stage2_bundle_dir == tmp_path
    assert main_window._popt_staged_report is None
    assert main_window._btn_optimizer_graph.isEnabled()
    assert not hasattr(main_window, "_btn_apply_row")
    assert shown == [True]
