"""Real image tracking and DIC agree through single and batch entry points."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters
from src.core.io_handler import ImageLoader
from src.gui.app_window import AnalysisThread
from src.gui.batch_panel import _iter_cpu_batch_results, _prepare_batch_reference


@pytest.mark.parametrize("reference", ["sequential", "adaptive"])
def test_image_prepass_and_matching_agree_between_single_batch_and_direct(
    app, tmp_path, reference,
):
    # Integer translations preserve the same independently known image values
    # across PNG IO. Each 12 px jump exceeds the 5 px local search radius.
    rng = np.random.default_rng(202610219)
    image = cv2.GaussianBlur(rng.integers(20, 235, (180, 240), np.uint8), (5, 5), .8)
    frames = []
    source = tmp_path / "frames"
    source.mkdir()
    for index in range(4):
        frame = cv2.warpAffine(image, np.float64([[1, 0, index*12], [0, 1, 0]]),
                               (240, 180), flags=cv2.INTER_NEAREST)
        frames.append(frame)
        assert cv2.imwrite(str(source / f"{index:03}.png"), frame)
    params = DICParameters(
        subset_size=31, step_size=22, search_range=5, n_workers=1,
        subpixel_method="icgn", icgn_interp="bspline5", icgn_fallback="nan",
        global_motion_comp=True, update_reference=reference == "sequential",
        adaptive_reference=reference == "adaptive",
    )
    roi = (65, 50, 75, 75)
    direct = DICEngine(params)
    single_loader = ImageLoader.from_folder(str(source))
    batch_loader = ImageLoader.from_folder(str(source))
    try:
        direct.set_reference_image(image, roi)
        expected = [direct.process_frame(frame) for frame in frames[1:]]
        single = AnalysisThread(single_loader, params, roi=roi)
        errors, done = [], []
        single.error.connect(errors.append)
        single.analysis_done.connect(done.append)
        single.run()
        assert errors == [] and done == [True]
        ref, iterator, start = _prepare_batch_reference(batch_loader, None)
        plans = []
        batch = list(_iter_cpu_batch_results(
            ref, roi, params, iterator, expected=3, start_at=start,
            job_start=0, job_step=1, source=str(source), is_cancelled=lambda: False,
            budget={"frame_workers": 2, "subset_threads": 1,
                    "memory_budget_bytes": 128 * 1024**2},
            loader=batch_loader, plan_cb=plans.append,
        ))
        assert plans[0]["mode"] == "sequential"
        assert plans[0]["reduction_reason"] == "reference_dependency"
        assert len(single.results) == len(batch) == len(expected) == 3
        for index, (ordinary, one, many) in enumerate(zip(expected, single.results, batch), 1):
            for result in (ordinary, one, many):
                np.testing.assert_allclose(result.u, index*12, atol=.02, rtol=0)
                np.testing.assert_allclose(result.v, 0, atol=.02, rtol=0)
            for result in (one, many):
                np.testing.assert_array_equal(result.displacements, ordinary.displacements)
                np.testing.assert_array_equal(result.correlation, ordinary.correlation)
    finally:
        direct.close()
        single_loader.close()
        batch_loader.close()
