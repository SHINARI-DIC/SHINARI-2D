"""Tests for preprocessing serialization, execution, and GUI settings."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))



import numpy as np
import pytest
import tifffile

from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.steps import (
    BCAdjustStep,
    CLAHEStep,
    GaussianBlurStep,
    I0CorrectionStep,
    LogTransformStep,
    OutlierRemovalStep,
    TemporalAverageStep,
)


# ============================================================
# JSON round trip
# ============================================================

def test_pipeline_json_roundtrip() -> None:
    p = ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path="/tmp/bg.tif"),
            OutlierRemovalStep(radius=3, threshold=0.05, which="Both"),
            BCAdjustStep(
                roi_x=10, roi_y=20, roi_width=100, roi_height=50, ref_slice=5
            ),
        ]
    )
    p.steps[1].enabled = False  # the disabled flag should also be restored

    text = p.to_json()
    restored = ProcessingPipeline.from_json(text)

    assert len(restored) == 3
    assert isinstance(restored.steps[0], I0CorrectionStep)
    assert restored.steps[0].bg_path == "/tmp/bg.tif"

    assert isinstance(restored.steps[1], OutlierRemovalStep)
    assert restored.steps[1].radius == 3
    assert restored.steps[1].threshold == pytest.approx(0.05)
    assert restored.steps[1].which == "Both"
    assert restored.steps[1].enabled is False

    assert isinstance(restored.steps[2], BCAdjustStep)
    assert restored.steps[2].roi_x == 10
    assert restored.steps[2].roi_height == 50
    assert restored.steps[2].ref_slice == 5


def test_pipeline_json_roundtrip_clahe() -> None:
    """The CLAHE step is restored via STEP_REGISTRY."""
    p = ProcessingPipeline(steps=[CLAHEStep(clip_limit=3.0, tile_grid=16)])
    restored = ProcessingPipeline.from_json(p.to_json())
    assert len(restored) == 1
    assert isinstance(restored.steps[0], CLAHEStep)
    assert restored.steps[0].clip_limit == pytest.approx(3.0)
    assert restored.steps[0].tile_grid == 16


def test_pipeline_unknown_step_raises() -> None:
    bad = '{"schema_version": "1.0", "steps": [{"name": "made_up", "params": {}}]}'
    with pytest.raises(ValueError):
        ProcessingPipeline.from_json(bad)


def test_pipeline_rejects_unknown_schema_but_accepts_legacy_missing_schema() -> None:
    with pytest.raises(ValueError, match="schema_version"):
        ProcessingPipeline.from_json(
            '{"schema_version": "future", "steps": []}'
        )

    legacy = ProcessingPipeline.from_json('{"steps": []}')
    assert len(legacy) == 0


# ============================================================
# Apply behavior
# ============================================================

def test_pipeline_apply_full_stack(tmp_path: Path) -> None:
    """Apply I0 -> Outlier -> BC to a stack; ctx should end up with bc_min/max."""
    bg = np.full((6, 6), 2.0, dtype=np.float32)
    bg_path = tmp_path / "bg.tif"
    tifffile.imwrite(str(bg_path), bg)

    stack = np.full((3, 6, 6), 4.0, dtype=np.float32)
    # Plant a single hot pixel
    stack[1, 3, 3] = 50.0

    pipeline = ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
            OutlierRemovalStep(radius=1, threshold=0.5, which="Bright"),
            BCAdjustStep(roi_x=0, roi_y=0, roi_width=4, roi_height=4, ref_slice=1),
        ]
    )
    ctx: dict = {}
    out = pipeline.apply(stack, ctx=ctx)

    assert out.dtype == np.float32
    assert out.shape == stack.shape
    # I0 correction gives 4/2 = 2.0
    # Outlier removal should also replace the hot pixel with 2.0
    np.testing.assert_allclose(out, 2.0)
    assert ctx.get("bc_min") == pytest.approx(2.0)
    assert ctx.get("bc_max") == pytest.approx(2.0 + 1e-6, rel=0.0, abs=1e-8)
    assert ctx["bc_max"] > ctx["bc_min"]


def test_pipeline_disabled_step_skipped(tmp_path: Path) -> None:
    bg = np.full((4, 4), 2.0, dtype=np.float32)
    bg_path = tmp_path / "bg.tif"
    tifffile.imwrite(str(bg_path), bg)

    stack = np.full((2, 4, 4), 4.0, dtype=np.float32)
    pipeline = ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
        ]
    )
    pipeline.steps[0].enabled = False
    out = pipeline.apply(stack)
    np.testing.assert_allclose(out, 4.0)  # not corrected


def test_pipeline_progress_callback(tmp_path: Path) -> None:
    bg_path = tmp_path / "bg.tif"
    tifffile.imwrite(str(bg_path), np.ones((4, 4), dtype=np.float32))
    pipeline = ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
            OutlierRemovalStep(),
        ]
    )
    calls: list = []
    pipeline.apply(
        np.ones((2, 4, 4), dtype=np.float32),
        progress_cb=lambda i, n, name: calls.append((i, n, name)),
    )
    # First step start, second step start, completion notice: 3 calls or more in total
    assert len(calls) >= 3
    assert calls[-1][2] == "done"


# ============================================================
# TemporalAverage split helper
# ============================================================

def test_split_at_temporal_returns_three_segments() -> None:
    """An enabled step sequence is split into three segments around temporal."""
    p = ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path="/x"),
            LogTransformStep(),
            TemporalAverageStep(n_frames=3),
            GaussianBlurStep(sigma=1.0),
            BCAdjustStep(),
        ]
    )
    pre, temporal, post = p._split_at_temporal()
    assert len(pre) == 2 and isinstance(pre[0], I0CorrectionStep)
    assert isinstance(temporal, TemporalAverageStep)
    assert len(post) == 2 and isinstance(post[0], GaussianBlurStep)


def test_split_at_temporal_no_temporal() -> None:
    p = ProcessingPipeline(
        steps=[I0CorrectionStep(bg_path="/x"), BCAdjustStep()]
    )
    pre, temporal, post = p._split_at_temporal()
    assert temporal is None
    assert len(pre) == 2 and len(post) == 0


def test_has_temporal_step_skips_disabled() -> None:
    p = ProcessingPipeline(
        steps=[TemporalAverageStep(n_frames=3)]
    )
    assert p.has_temporal_step() is True
    p.steps[0].enabled = False
    assert p.has_temporal_step() is False


def test_apply_rejects_stack_above_size_limit_with_temporal(tmp_path: Path) -> None:
    """An input above the lowered temporal-step size limit raises MemoryError."""
    p = ProcessingPipeline(
        steps=[
            TemporalAverageStep(n_frames=3),
        ]
    )
    # Use a small allocated array and lower the configured input-size limit.
    orig = ProcessingPipeline.APPLY_MAX_STACK_BYTES
    try:
        ProcessingPipeline.APPLY_MAX_STACK_BYTES = 1024  # 1 KiB limit
        above_limit = np.zeros((10, 32, 32), dtype=np.float32)  # 40 KiB > 1 KiB
        with pytest.raises(MemoryError, match="apply_streaming_with_temporal"):
            p.apply(above_limit)
    finally:
        ProcessingPipeline.APPLY_MAX_STACK_BYTES = orig


def test_apply_size_limit_does_not_apply_without_temporal() -> None:
    """A non-temporal pipeline processes an input above the lowered size limit."""
    p = ProcessingPipeline(
        steps=[
            # No temporal: just gaussian.
            GaussianBlurStep(sigma=0.5),
        ]
    )
    orig = ProcessingPipeline.APPLY_MAX_STACK_BYTES
    try:
        ProcessingPipeline.APPLY_MAX_STACK_BYTES = 1024
        above_limit = np.zeros((3, 32, 32), dtype=np.float32)  # 12 KiB > 1 KiB
        out = p.apply(above_limit)  # OK
        assert out.shape == above_limit.shape
    finally:
        ProcessingPipeline.APPLY_MAX_STACK_BYTES = orig


def test_apply_streaming_with_temporal_bc_matches_eager(tmp_path: Path) -> None:
    """Compare brightness/contrast bounds for the configured temporal pipeline."""
    bg = np.full((6, 6), 2.0, dtype=np.float32)
    bg_path = tmp_path / "bg.tif"
    tifffile.imwrite(str(bg_path), bg)

    rng = np.random.default_rng(seed=314159)
    stack = rng.uniform(1.0, 10.0, size=(5, 6, 6)).astype(np.float32)
    stack_path = tmp_path / "stack.tif"
    tifffile.imwrite(str(stack_path), stack)

    pipeline = ProcessingPipeline(
        steps=[
            I0CorrectionStep(bg_path=str(bg_path)),
            LogTransformStep(norm=1.0, sign="negative"),
            TemporalAverageStep(n_frames=3, mode="centered"),
            GaussianBlurStep(sigma=0.8),
            BCAdjustStep(roi_x=0, roi_y=0, roi_width=4, roi_height=4, ref_slice=2),
        ]
    )

    eager_ctx: dict = {"ref_slice": 2}
    pipeline.apply(stack, ctx=eager_ctx)

    from src.preprocess.stack_io import ImageStack
    img = ImageStack.from_path(stack_path)
    streamed_ctx = pipeline.apply_streaming_with_temporal(
        img, {"ref_slice": 2},
        on_frame=lambda i, out, c: None,
    )
    assert streamed_ctx["bc_min"] == pytest.approx(eager_ctx["bc_min"], rel=1e-4)
    assert streamed_ctx["bc_max"] == pytest.approx(eager_ctx["bc_max"], rel=1e-4)


def test_preprocess_window_starts_empty_and_loads_saved_settings(app, tmp_path, monkeypatch) -> None:
    from src.gui.preprocess.main_window import MainWindow

    errors = []
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "critical", lambda *_args: errors.append(_args))
    window = MainWindow()
    try:
        assert window.pipeline_panel.pipeline.steps == []
        preset_path = tmp_path / "my_settings.json"
        preset_path.write_text(
            ProcessingPipeline(steps=[GaussianBlurStep(sigma=1.0)]).to_json(),
            encoding="utf-8",
        )
        window._load_preset_file(preset_path)
        assert errors == []
        steps = window.pipeline_panel.pipeline.steps
        assert len(steps) == 1
        assert isinstance(steps[0], GaussianBlurStep)
    finally:
        window.close()


def test_preprocess_batch_video_playback_rate_starts_at_30_images_per_second(app) -> None:
    from src.gui.preprocess.batch_dialog import BatchDialog

    dialog = BatchDialog(ProcessingPipeline(steps=[]))
    try:
        assert dialog.fps_spin.value() == 30.0
        assert not dialog.write_avi_box.isChecked()
    finally:
        dialog.close()


def test_fixed_pattern_removal_is_not_offered_in_the_add_menu() -> None:
    """Fixed pattern removal is absent from the add-step menu."""
    from src.gui.preprocess.pipeline_panel import _STEP_ADD_LABELS

    assert "固定パターン除去" not in _STEP_ADD_LABELS
    for factory in _STEP_ADD_LABELS.values():
        assert type(factory()).name != "fixed_pattern_removal"


def test_legacy_preset_with_fixed_pattern_removal_still_loads() -> None:
    """Deserialize a legacy preset containing disabled fixed pattern removal."""
    from src.preprocess.steps import FixedPatternRemovalStep

    legacy = json.dumps({
        "schema_version": "1.0",
        "steps": [
            {"name": "i0_correction", "enabled": True, "params": {"bg_path": ""}},
            {"name": "fixed_pattern_removal", "enabled": False, "params": {}},
        ],
    })
    p = ProcessingPipeline.from_json(legacy)
    assert len(p) == 2
    assert isinstance(p.steps[1], FixedPatternRemovalStep)


def test_preprocess_gui_saved_settings_directory_without_cwd_fallback(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    from src.gui.preprocess.batch_dialog import BatchDialog
    from src.gui.preprocess.main_window import MainWindow

    expected = Path(__file__).resolve().parents[1] / "presets" / "preprocess"
    assert MainWindow.DEFAULT_PRESETS_DIR == expected
    assert BatchDialog._find_builtin_presets_dir() == (expected if expected.is_dir() else None)
