"""Regression tests for custom-reference handling in batch analysis.

The tests exercise serial batch execution and the job-process entry point with
a range reference from a separate folder. They check the prepared reference and
saved preset fields, reference-schema precedence, and legacy preset fields.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest


def _write_sequences(tmp_path: Path, name: str) -> tuple[Path, Path, np.ndarray]:
    rng = np.random.default_rng(7301)
    base = (rng.random((64, 64)) * 255).astype(np.uint8)

    analysis = tmp_path / f"analysis-{name}"
    reference = tmp_path / f"reference-{name}"
    analysis.mkdir()
    reference.mkdir()
    for index in range(4):
        matrix = np.float32([[1, 0, index * 0.2], [0, 1, index * 0.1]])
        frame = cv2.warpAffine(base, matrix, (64, 64))
        assert cv2.imwrite(str(analysis / f"Img{index:06d}.tif"), frame)
        # Every selected frame is identical, making the expected average exact.
        assert cv2.imwrite(str(reference / f"Img{index:06d}.tif"), base)
    return analysis, reference, base


def _params_dict() -> dict:
    return {
        "method": "TplMatch",
        "subset_size": 15,
        "step_size": 8,
        "search_range": 5,
        "update_reference": False,
        "n_workers": 1,
    }


@pytest.mark.parametrize("execution", ["serial", "job_process"])
def test_batch_paths_use_range_reference_and_roundtrip_new_preset(
    tmp_path, monkeypatch, execution,
):
    from src.core.dic_engine import DICParameters
    from src.core.io_handler import ProjectFile
    from src.core.reference_builder import ReferenceFrameConfig
    from src.gui import batch_panel

    analysis, reference, expected_reference = _write_sequences(
        tmp_path, execution,
    )
    config = ReferenceFrameConfig(
        enabled=True,
        use_range=True,
        source_path=str(reference),
        ref_start=1,
        ref_end=3,
        ref_step=1,
    )

    observed = []
    real_prepare = batch_panel._prepare_batch_reference

    def recording_prepare(loader, received_config, **kwargs):
        prepared = real_prepare(loader, received_config, **kwargs)
        observed.append((received_config, prepared[0].copy(), prepared[2]))
        return prepared

    monkeypatch.setattr(
        batch_panel, "_prepare_batch_reference", recording_prepare,
    )
    save_root = tmp_path / f"out-{execution}"

    if execution == "job_process":
        outcome = batch_panel._run_one_job_in_subprocess(
            {
                "path": str(analysis),
                "n_source_frames": 4,
                "start_frame": 0,
                "end_frame": 4,
                "step": 1,
                "fps": 30.0,
            },
            _params_dict(),
            str(save_root),
            None,
            False,
            False,
            config.to_dict(),
            1,
        )
        assert outcome["status"] == "ok", outcome.get("message")
        project_path = Path(outcome["project_dir"])
    else:
        thread = batch_panel.BatchAnalysisThread(
            jobs=[batch_panel.BatchJob(
                path=analysis,
                fps=30.0,
                start_frame=0,
                end_frame=4,
                step=1,
                n_source_frames=4,
            )],
            params=DICParameters(**_params_dict()),
            save_root=save_root,
            ref_config=config,
            max_workers=1,
        )
        thread._run_serial()
        outputs = list(save_root.glob("*.dicproj"))
        assert len(outputs) == 1
        project_path = outputs[0]

    assert len(observed) == 1
    received_config, actual_reference, start_at = observed[0]
    assert received_config.use_range is True
    assert received_config.source_path == str(reference)
    assert start_at == 0  # a custom reference keeps every analysis frame
    np.testing.assert_allclose(
        actual_reference, expected_reference.astype(np.float32), atol=0.0,
    )

    loaded = ProjectFile.load(str(project_path))
    assert loaded.n_frames == 4
    assert loaded.preset["ref_custom_enabled"] is True
    assert loaded.preset["ref_source_mode"] == "folder"
    assert loaded.preset["ref_source_path"] == str(reference)
    assert loaded.preset["ref_start"] == 1
    assert loaded.preset["ref_end"] == 3
    assert loaded.preset["ref_step"] == 1
    # Range-reference presets disable the legacy averaging flag.
    assert loaded.preset["ref_avg_enabled"] is False


def test_batch_override_reads_new_reference_schema_and_normalizes_open_end():
    from src.gui.batch_panel import BatchAnalysisPanel

    holder = SimpleNamespace(
        _override_preset={
            "ref_custom_enabled": True,
            "ref_source_mode": "file",
            "ref_source_path": "C:/reference/stack.tif",
            "ref_start": 4,
            "ref_end": -1,
            "ref_step": 2,
            # Explicit custom-reference fields take priority over legacy averaging fields.
            "ref_avg_enabled": False,
        },
        _ref_config_provider=None,
    )
    config = BatchAnalysisPanel._resolve_ref_config(holder)

    assert config.enabled is True
    assert config.use_range is True
    assert config.source_path == "C:/reference/stack.tif"
    assert config.ref_start == 4
    assert config.ref_end is None
    assert config.ref_step == 2


def test_legacy_reference_preset_keeps_legacy_semantics():
    from src.gui.batch_panel import _build_dicproj_preset

    preset = _build_dicproj_preset(
        params_dict=_params_dict(),
        job_dict={"fps": 30.0, "start_frame": 10, "end_frame": 30, "step": 2},
        ref_config_dict={
            "enabled": True,
            "use_range": False,
            "n_frames": 7,
            "start_offset": 2,
        },
    )

    assert preset["ref_avg_enabled"] is True
    assert preset["ref_avg_n_frames"] == 7
    assert preset["ref_avg_start_offset"] == 2
    # Legacy presets omit the custom-reference flag so readers can identify
    # the legacy averaging fields.
    assert "ref_custom_enabled" not in preset
