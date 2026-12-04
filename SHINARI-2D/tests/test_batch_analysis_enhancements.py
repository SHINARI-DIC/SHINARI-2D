"""Test batch preprocessing, saved settings, result summaries, and warnings."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.dic_engine import DICParameters, DICResult
from src.core.reference_builder import ReferenceFrameConfig
from src.core.temporal_integration import ALGORITHM_VERSION
from src.gui import batch_panel
from src.gui.batch_panel import (
    BatchAnalysisPanel,
    _aggregate_progressive_diagnostics,
    _build_confidence_temporal_cache,
    _build_dicproj_preset,
    _canonical_confidence_temporal_preset_value,
    _confidence_temporal_params_from_preset,
    _prepare_batch_imaging_sources,
)


def test_batch_imaging_preprocesses_analysis_and_separate_reference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check source routing with a mocked preprocessing runner."""
    calls: list[tuple[Path, Path, str]] = []

    def fake_run(source, pipeline_json, out_dir=None, **_kwargs):
        calls.append((Path(source), Path(out_dir), pipeline_json))
        return SimpleNamespace(
            ok=True, out_dir=Path(out_dir), cancelled=False, message=""
        )

    monkeypatch.setattr(batch_panel.imaging, "run_imaging", fake_run)
    analysis = tmp_path / "analysis.avi"
    reference = tmp_path / "reference.tif"
    config = ReferenceFrameConfig(
        enabled=True,
        use_range=True,
        source_path=str(reference),
        ref_start=0,
        ref_end=1,
    )
    extra = {
        "imaging": {
            "enabled": True,
            "pipeline": {
                "schema_version": "1.0",
                "steps": [{"type": "normalize", "enabled": True}],
            },
        }
    }

    processed, effective_ref = _prepare_batch_imaging_sources(
        analysis, config, extra
    )

    assert len(calls) == 2
    assert calls[0][0] == analysis.resolve()
    assert calls[1][0] == reference.resolve()
    assert processed == calls[0][1]
    assert effective_ref is not None
    assert Path(effective_ref.source_path) == calls[1][1]
    assert calls[0][2] == calls[1][2]
    assert config.source_path == str(reference)


def test_batch_preset_preserves_imaging_provenance() -> None:
    imaging_state = {
        "enabled": True,
        "pipeline": {"schema_version": "1.0", "steps": []},
    }
    preset = _build_dicproj_preset(
        params_dict={"method": "TplMatch", "subset_size": 15},
        job_dict={"fps": 1000.0, "start_frame": 0,
                  "end_frame": 2, "step": 1},
        extra_preset={"imaging": imaging_state},
    )
    assert preset["imaging"] == imaging_state


@pytest.mark.parametrize("damaged_extra", [None, [], "not-a-mapping"])
def test_active_batch_fails_closed_when_params_extra_is_not_mapping(
    damaged_extra: object,
) -> None:
    panel = SimpleNamespace(
        _thread=SimpleNamespace(_params=SimpleNamespace(
            method="TplMatch", fixed_reference_carryover=True,
            extra=damaged_extra))
    )

    assert BatchAnalysisPanel.active_run_uses_research_features(panel) is True


@pytest.mark.parametrize(
    "params,expected_research",
    [
        (DICParameters(method="muDIC"), True),
        (DICParameters(update_reference=True), True),
        (DICParameters(global_motion_comp=True, fixed_reference_carryover=True), True),
        # Standard analysis always carries over (2026-11-10), so ZNCC
        # without carry-over, the retired adaptive path included, is research.
        (DICParameters(), True),
        (DICParameters(adaptive_reference=True), True),
        (DICParameters(fixed_reference_carryover=True), False),
        (DICParameters(displacement_smoothing_sigma=1.5,
                       fixed_reference_carryover=True), True),
        (DICParameters(preprocess_static_layer=True,
                       fixed_reference_carryover=True), True),
        (DICParameters(
            subpixel_method="icgn",
            strain_source="icgn_affine",
            fixed_reference_carryover=True,
        ), True),
    ],
    ids=[
        "mudic",
        "sequential-reference",
        "global-motion",
        "fixed-reference-without-carryover",
        "adaptive-reference",
        "standard-carryover",
        "displacement-smoothing",
        "ghost-removal",
        "icgn-affine-strain",
    ],
)
def test_active_batch_detects_dic_lab_mode_settings(params, expected_research) -> None:
    panel = SimpleNamespace(
        _thread=SimpleNamespace(_params=params, _extra_preset={})
    )

    assert BatchAnalysisPanel.active_run_uses_research_features(panel) is expected_research


def test_active_batch_detects_incompressibility_as_lab_mode_input() -> None:
    panel = SimpleNamespace(
        _thread=SimpleNamespace(
            _params=DICParameters(fixed_reference_carryover=True),
            _extra_preset={"incompressibility_enabled": True},
        )
    )

    assert BatchAnalysisPanel.active_run_uses_research_features(panel) is True


def test_active_standard_batch_does_not_block_profile_switch() -> None:
    panel = SimpleNamespace(
        _thread=SimpleNamespace(
            _params=DICParameters(fixed_reference_carryover=True),
            _extra_preset={"incompressibility_enabled": False},
        )
    )

    assert BatchAnalysisPanel.active_run_uses_research_features(panel) is False


def _series(n_frames: int = 31) -> list[DICResult]:
    """Create a 2-by-3 grid with 50 Hz displacements sampled at 2000 frames/s."""
    output: list[DICResult] = []
    grid_x = np.tile(np.arange(3, dtype=np.float32), (2, 1))
    grid_y = np.tile(np.arange(2, dtype=np.float32)[:, None], (1, 3))
    for index in range(n_frames):
        phase = 2.0 * np.pi * 50.0 * index / 2000.0
        u = np.full((2, 3), np.sin(phase), dtype=np.float32)
        v = np.full((2, 3), np.cos(phase), dtype=np.float32)
        zeros = np.zeros((2, 3), dtype=np.float32)
        output.append(DICResult(
            displacements=np.stack((u, v), axis=-1),
            correlation=np.full((2, 3), 0.9, dtype=np.float32),
            exx=zeros,
            eyy=zeros,
            exy=zeros,
            grid_x=grid_x + u,
            grid_y=grid_y + v,
            backend="OpenCV/TplMatch",
        ))
    return output


def test_batch_preset_preserves_progressive_and_temporal_settings() -> None:
    progressive = {
        "enabled": True,
        "start_subset_size": 33,
        "subset_step": 4,
        "refine_search_radii": [4, 8, 12],
    }
    temporal = {"enabled": True, "window_frames": 21, "cutoff_hz": 200.0}
    preset = _build_dicproj_preset(
        params_dict={"method": "TplMatch", "subset_size": 15},
        job_dict={"fps": 2000.0, "start_frame": 0,
                  "end_frame": 31, "step": 1},
        extra_preset={
            "progressive_subset": progressive,
            "confidence_temporal_integration": temporal,
        },
    )
    assert preset["progressive_subset"] == progressive
    assert preset["confidence_temporal_integration"] == {
        "schema_version": 1,
        "method": "correlation_confidence_temporal_integration",
        "algorithm_version": ALGORITHM_VERSION,
        "parameters": temporal,
    }


@pytest.mark.parametrize(
    ("enabled", "saved_lambda"),
    [(False, 0.0), (True, 50.0)],
)
def test_batch_preset_preserves_effective_displacement_regularization(
    enabled: bool,
    saved_lambda: float,
) -> None:
    preset = _build_dicproj_preset(
        params_dict={
            "method": "TplMatch",
            "subset_size": 15,
            "disp_reg_lambda": 50.0,
        },
        job_dict={"fps": 2000.0, "start_frame": 0,
                  "end_frame": 31, "step": 1},
        extra_preset={"disp_reg_enabled": enabled},
    )
    assert preset["disp_reg_enabled"] is enabled
    assert preset["disp_reg_lambda"] == saved_lambda


def test_batch_aggregates_progressive_diagnostics() -> None:
    results = _series(2)
    results[0].progressive_diagnostics = {
        "point_count": 6,
        "progressive_success_count": 5,
        "single_pass_fallback_count": 1,
        "single_pass_fallback_success_count": 1,
        "single_pass_fallback_failure_count": 0,
        "boundary_expansion_count": 2,
        "icgn_refinement_attempt_count": 5,
        "icgn_refinement_success_count": 4,
        "icgn_refinement_retained_count": 1,
        "fallback_reasons": {"boundary": 1},
    }
    results[1].progressive_diagnostics = {
        "point_count": 6,
        "progressive_success_count": 4,
        "single_pass_fallback_count": 2,
        "single_pass_fallback_success_count": 1,
        "single_pass_fallback_failure_count": 1,
        "boundary_expansion_count": 1,
        "icgn_refinement_attempt_count": 4,
        "icgn_refinement_success_count": 3,
        "icgn_refinement_retained_count": 1,
        "fallback_reasons": {"boundary": 2},
    }

    summary = _aggregate_progressive_diagnostics(results)

    assert summary["frames_with_diagnostics"] == 2
    assert summary["point_count"] == 12
    assert summary["progressive_success_count"] == 9
    assert summary["icgn_refinement_attempt_count"] == 9
    assert summary["icgn_refinement_success_count"] == 7
    assert summary["icgn_refinement_retained_count"] == 2
    assert summary["fallback_reasons"] == {"boundary": 3}


def test_disabled_temporal_preset_returns_no_parameters() -> None:
    assert _confidence_temporal_params_from_preset(None) is None
    assert _confidence_temporal_params_from_preset({
        "confidence_temporal_integration": {"enabled": False}
    }) is None


@pytest.mark.parametrize(
    "legacy_algorithm",
    [
        "zncc2_uv_dct_huber_v1",
        "zncc2_uv_dct_svd_info_envelope_v2",
    ],
)
def test_batch_migrates_legacy_nested_temporal_presets(
    legacy_algorithm: str,
) -> None:
    params = _confidence_temporal_params_from_preset({
        "confidence_temporal_integration": {
            "schema_version": 1,
            "method": "correlation_confidence_temporal_integration",
            "algorithm_version": legacy_algorithm,
            "parameters": {
                "enabled": True,
                "window_frames": 21,
                "cutoff_hz": 200.0,
            },
        }
    })
    assert params is not None
    assert params.enabled
    assert params.window_frames == 21
    assert params.cutoff_hz == 200.0
    migrated = _canonical_confidence_temporal_preset_value({
        "schema_version": 1,
        "method": "correlation_confidence_temporal_integration",
        "algorithm_version": legacy_algorithm,
        "parameters": {
            "enabled": True,
            "window_frames": 21,
            "cutoff_hz": 200.0,
        },
    })
    assert migrated["algorithm_version"] == ALGORITHM_VERSION


@pytest.mark.parametrize(
    "algorithm", ["future_incompatible_algorithm", None, ["not", "hashable"]]
)
def test_unknown_batch_temporal_algorithm_is_rejected(algorithm: object) -> None:
    with pytest.raises(ValueError, match="algorithm"):
        _canonical_confidence_temporal_preset_value({
            "schema_version": 1,
            "method": "correlation_confidence_temporal_integration",
            "algorithm_version": algorithm,
            "parameters": {"enabled": True},
        })


@pytest.mark.parametrize("schema", [True, 1.9, "1", 1.0, None, []])
def test_malformed_batch_temporal_schema_is_rejected(schema: object) -> None:
    with pytest.raises(ValueError, match="schema"):
        _canonical_confidence_temporal_preset_value({
            "schema_version": schema,
            "method": "correlation_confidence_temporal_integration",
            "algorithm_version": ALGORITHM_VERSION,
            "parameters": {"enabled": True},
        })


@pytest.mark.parametrize("malformed_enabled", ["false", "true", 0, 1, None, []])
def test_malformed_batch_temporal_enabled_value_fails_closed(
    malformed_enabled: object,
) -> None:
    canonical = _canonical_confidence_temporal_preset_value({
        "enabled": malformed_enabled,
        "window_frames": 21,
        "cutoff_hz": 200.0,
    })

    assert canonical["parameters"]["enabled"] is False


@pytest.mark.parametrize("malformed_window", [True, False, 21.0, "21", None, []])
def test_malformed_batch_temporal_window_is_rejected_when_enabled(
    malformed_window: object,
) -> None:
    with pytest.raises(ValueError, match="explicit window and cutoff"):
        _canonical_confidence_temporal_preset_value({
            "enabled": True,
            "window_frames": malformed_window,
            "cutoff_hz": 123.0,
        })


@pytest.mark.parametrize("malformed_cutoff", [True, False, "1", None, []])
def test_malformed_batch_temporal_cutoff_is_rejected_when_enabled(
    malformed_cutoff: object,
) -> None:
    with pytest.raises(ValueError, match="explicit window and cutoff"):
        _canonical_confidence_temporal_preset_value({
            "enabled": True,
            "window_frames": 21,
            "cutoff_hz": malformed_cutoff,
        })


def test_batch_temporal_unset_and_explicit_zero_are_distinct() -> None:
    unset = _canonical_confidence_temporal_preset_value({"enabled": False})
    assert unset["parameters"] == {
        "enabled": False, "window_frames": None, "cutoff_hz": None,
    }
    zero = _canonical_confidence_temporal_preset_value({
        "enabled": True, "window_frames": 21, "cutoff_hz": 0.0,
    })
    assert zero["parameters"]["cutoff_hz"] == 0.0
    assert _confidence_temporal_params_from_preset({
        "confidence_temporal_integration": zero,
    }).cutoff_hz == 0.0


def test_unknown_temporal_integration_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown"):
        _confidence_temporal_params_from_preset({
            "confidence_temporal_integration": {
                "enabled": True,
                "window_frames": 21,
                "cutoff_hz": 200.0,
                "peak_reselection": True,
            }
        })


def test_batch_builds_separate_temporal_cache_with_method_metadata() -> None:
    raw = _series()
    integrated, metadata, warning = _build_confidence_temporal_cache(
        raw,
        {"confidence_temporal_integration": {
            "enabled": True,
            "window_frames": 21,
            "cutoff_hz": 200.0,
        }},
        fps=2000.0,
        frame_step=1,
        step_size=1,
        displacement_smoothing_sigma=0.0,
        strain_window=1,
        disp_reg_lambda=0.0,
        strain_measure="engineering",
    )
    assert integrated is not None and len(integrated) == len(raw)
    assert metadata is not None
    assert metadata["peak_reselection"] is False
    assert metadata["uses_full_6x6_information_matrix"] is False
    assert metadata[
        "equivalent_to_validated_full_6x6_information_method"
    ] is False
    assert metadata["worker_context"]["effective_fps"] == 2000.0
    assert tuple(metadata["params_key"])
    assert warning == ""
    np.testing.assert_array_equal(raw[15].u, _series()[15].u)


def test_batch_temporal_no_samples_returns_user_visible_warning() -> None:
    raw = _series()
    for result in raw:
        result.correlation[:] = np.nan

    integrated, metadata, warning = _build_confidence_temporal_cache(
        raw,
        {"confidence_temporal_integration": {
            "enabled": True,
            "window_frames": 21,
            "cutoff_hz": 200.0,
        }},
        fps=2000.0,
        frame_step=1,
        step_size=1,
        displacement_smoothing_sigma=0.0,
        strain_window=1,
        disp_reg_lambda=0.0,
        strain_measure="engineering",
    )

    assert integrated is None
    assert metadata is None
    assert "生の結果だけを保存" in warning


def test_batch_warning_remains_visible_after_success(
    app,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    panel = BatchAnalysisPanel(params_provider=lambda: None)  # type: ignore[arg-type]
    job = batch_panel.BatchJob(
        path=tmp_path / "sample.avi",
        fps=30.0,
        start_frame=0,
        end_frame=2,
        step=1,
        n_source_frames=2,
    )
    panel._jobs = [job]
    panel._append_row(job)
    panel._row_map = [0]
    panel._frames_per_job = [2]
    panel._total_frames = 2
    panel._job_pct = {}
    monkeypatch.setattr(panel, "_accept_current_worker_signal", lambda: True)
    notices: list[str] = []
    monkeypatch.setattr(
        batch_panel.QMessageBox,
        "information",
        lambda _parent, _title, message: notices.append(str(message)),
    )

    warning = "解析結果に注意があります。"
    panel._on_job_warning(0, warning)
    panel._on_job_finished(0, str(tmp_path / "sample.dicproj"))
    panel._on_all_finished(1, 1)

    status_item = panel._table.item(0, batch_panel._COL_STATUS)
    assert status_item is not None
    assert "注意" in status_item.text()
    assert status_item.toolTip() == warning
    assert panel._warning_count == 1
    assert notices and "注意" in notices[0]
    panel.deleteLater()
