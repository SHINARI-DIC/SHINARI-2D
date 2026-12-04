"""Test batch preflight checks for correlation-weighted time-series estimation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.dic_engine import DICParameters
from src.core.reference_builder import ReferenceFrameConfig
from src.gui.batch_panel import (
    BatchAnalysisThread,
    BatchJob,
    _expected_batch_result_count,
    _preflight_confidence_temporal_batch_jobs,
)


def _job(
    *,
    name: str = "sample.avi",
    fps: float = 2000.0,
    start: int = 0,
    end: int = 22,
    step: int = 1,
    source_frames: int | None = None,
) -> BatchJob:
    return BatchJob(
        path=Path(name),
        fps=fps,
        start_frame=start,
        end_frame=end,
        step=step,
        n_source_frames=end if source_frames is None else source_frames,
    )


def _preset(*, window: int = 21, cutoff: float = 200.0) -> dict:
    return {
        "confidence_temporal_integration": {
            "enabled": True,
            "window_frames": window,
            "cutoff_hz": cutoff,
        }
    }


def test_temporal_preflight_is_inert_when_research_method_is_disabled() -> None:
    invalid_if_enabled = _job(fps=0.0, end=1, step=0)

    _preflight_confidence_temporal_batch_jobs(
        [invalid_if_enabled],
        {"confidence_temporal_integration": {"enabled": False}},
    )


@pytest.mark.parametrize(
    ("job", "preset", "message"),
    [
        (_job(step=0), _preset(), "間引き幅"),
        (_job(fps=0.0), _preset(), "0より大きい"),
        (_job(fps=30.0), _preset(cutoff=15.0), "遮断周波数"),
        (_job(end=21), _preset(), "20枚の見込み"),
        (_job(fps=10.0, end=6), _preset(window=5, cutoff=4.0),
         "全成分を残す"),
        (_job(fps=1000.0, end=132),
         _preset(window=131, cutoff=245.0), "計算上限の64個"),
    ],
    ids=[
        "nonpositive-frame-step",
        "nonpositive-effective-fps",
        "cutoff-at-nyquist",
        "too-few-results",
        "all-dct-modes-noop",
        "too-many-dct-modes",
    ],
)
def test_temporal_preflight_rejects_unusable_job_before_analysis(
    job: BatchJob,
    preset: dict,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _preflight_confidence_temporal_batch_jobs([job], preset)


@pytest.mark.parametrize(
    ("window", "cutoff"),
    [(None, None), (21, None), (None, 200.0)],
    ids=["both-unset", "cutoff-unset", "window-unset"],
)
def test_temporal_preflight_explains_unset_window_or_cutoff(
    window: int | None, cutoff: float | None,
) -> None:
    """Check concise settings-omission messages for GUI and file presets."""

    preset = {
        "confidence_temporal_integration": {
            "enabled": True,
            "window_frames": window,
            "cutoff_hz": cutoff,
        }
    }

    with pytest.raises(ValueError) as from_gui:
        _preflight_confidence_temporal_batch_jobs([_job()], preset)
    assert "時間窓と遮断周波数が未設定" in str(from_gui.value)
    assert "［シングル解析］タブ" in str(from_gui.value)
    # The message identifies the checkbox by its displayed label.
    assert "［相関重み付き時系列推定を使用］のチェック" in str(from_gui.value)
    assert "ファイルの形式" not in str(from_gui.value)
    assert len(str(from_gui.value).splitlines()) <= 2

    with pytest.raises(ValueError) as from_file:
        _preflight_confidence_temporal_batch_jobs(
            [_job()], preset, settings_from_file=True
        )
    assert "設定ファイル" in str(from_file.value)
    assert "シングル解析と同期" in str(from_file.value)
    assert len(str(from_file.value).splitlines()) <= 2


def test_temporal_preflight_unset_message_from_panel_checkbox_only(app) -> None:
    """Check the unset-settings warning when only the enable box is checked."""

    from src.gui.temporal_integration_panel import TemporalIntegrationPanel

    panel = TemporalIntegrationPanel()
    try:
        panel.set_research_mode(True)
        panel._enabled_checkbox.setChecked(True)
        preset = {"confidence_temporal_integration": panel.to_preset_value()}
    finally:
        panel.close()
        panel.deleteLater()

    with pytest.raises(ValueError, match="時間窓と遮断周波数が未設定"):
        _preflight_confidence_temporal_batch_jobs([_job()], preset)


def test_temporal_preflight_accounts_for_custom_reference_result_count() -> None:
    exactly_one_window = _job(end=21)

    with pytest.raises(ValueError, match="20枚の見込み"):
        _preflight_confidence_temporal_batch_jobs(
            [exactly_one_window],
            _preset(),
            ReferenceFrameConfig(enabled=False),
        )

    _preflight_confidence_temporal_batch_jobs(
        [exactly_one_window],
        _preset(),
        ReferenceFrameConfig(enabled=True, n_frames=1),
    )


@pytest.mark.parametrize(
    ("end", "custom_reference", "expected"),
    [
        (8, False, 3),
        (8, True, 4),
        (9, False, 4),
        (9, True, 5),
    ],
    ids=[
        "divisible-standard-reference",
        "divisible-independent-reference",
        "nondivisible-standard-reference",
        "nondivisible-independent-reference",
    ],
)
def test_expected_result_count_matches_range_and_reference_semantics(
    end: int, custom_reference: bool, expected: int,
) -> None:
    ref_config = (
        ReferenceFrameConfig(enabled=True, n_frames=1)
        if custom_reference
        else ReferenceFrameConfig(enabled=False)
    )
    assert _expected_batch_result_count(
        _job(end=end, step=2, source_frames=end),
        ref_config,
    ) == expected


def test_batch_thread_preflights_all_jobs_before_selecting_execution_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs = [
        _job(name="valid.avi", fps=2000.0),
        _job(name="invalid.avi", fps=30.0),
    ]
    thread = BatchAnalysisThread(
        jobs,
        DICParameters(),
        tmp_path,
        max_workers=2,
        extra_preset=_preset(cutoff=15.0),
    )
    entered: list[str] = []
    monkeypatch.setattr(thread, "_run_serial", lambda: entered.append("serial"))
    monkeypatch.setattr(
        thread, "_run_parallel", lambda: entered.append("parallel")
    )

    errors = []
    thread.job_error.connect(lambda index, message: errors.append((index, message)))
    thread.run()

    assert errors and any("invalid.avi" in message for _, message in errors)
    assert entered == []
    assert thread._terminal_summary == (0, 2)
