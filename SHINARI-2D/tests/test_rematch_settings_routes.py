"""The actual analysis detector follows correction settings on product routes."""

from dataclasses import asdict

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICParameters, OpenCVBackend
from src.core import correlation_rematch
from src.gui.batch_panel import (
    _bind_rematch_detector, _build_dicproj_preset,
    _correction_params_from_preset, dic_parameters_from_preset,
)


@pytest.mark.parametrize("name", ["rematch_outlier_threshold", "rematch_outlier_epsilon"])
@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_detector_cannot_enter_analysis(name, value):
    with pytest.raises(ValueError):
        DICParameters(**{name: value})


def test_live_existing_control_reaches_analysis_and_saved_preset(main_window):
    main_window._spin_corr_threshold.setValue(1.5)
    params = main_window._build_current_params()
    restored = dic_parameters_from_preset(main_window._preset_dict())
    assert params.rematch_outlier_threshold == restored.rematch_outlier_threshold == 1.5
    assert params.rematch_outlier_epsilon == main_window._correction_params().epsilon_px


def test_batch_override_and_saved_parameters_use_same_detector():
    base = DICParameters(rematch_outlier_threshold=3.0)
    preset = {"correction_enabled": True, "correction_threshold": 1.25,
              "rematch_outlier_epsilon": 0.2}
    bound = _bind_rematch_detector(base, preset)
    cp = _correction_params_from_preset(preset)
    saved = _build_dicproj_preset(asdict(bound), {})
    restored = dic_parameters_from_preset(saved)
    assert base.rematch_outlier_threshold == 3.0
    assert bound.rematch_outlier_threshold == restored.rematch_outlier_threshold == cp.outlier_threshold
    assert bound.rematch_outlier_epsilon == restored.rematch_outlier_epsilon == cp.epsilon_px


def test_real_engine_passes_configured_detector_to_image_preparation(monkeypatch):
    captured = []
    actual = correlation_rematch.prepare_rematch_evidence

    def record(*args, **kwargs):
        captured.append((kwargs["detector_threshold"], kwargs["detector_epsilon"]))
        return actual(*args, **kwargs)

    monkeypatch.setattr(correlation_rematch, "prepare_rematch_evidence", record)
    image = cv2.GaussianBlur(np.random.default_rng(817).normal(size=(96, 96)).astype(np.float32),
                            (0, 0), 0.8)
    params = DICParameters(subset_size=13, step_size=12, search_range=5,
                           subpixel_method="icgn", n_workers=1,
                           rematch_outlier_threshold=1.5, rematch_outlier_epsilon=0.2)
    backend = OpenCVBackend(params)
    backend.set_reference(image)
    try:
        result = backend.process_frame(image.copy())
        assert captured == [(1.5, 0.2)]
        assert np.isfinite(result.u).all()
    finally:
        backend.close()
