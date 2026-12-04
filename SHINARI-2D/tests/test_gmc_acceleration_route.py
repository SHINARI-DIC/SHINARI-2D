"""The product DIC route needs intermediate tracking after motion accelerates."""
import cv2
import numpy as np

from src.core.dic_engine import DICParameters
from src.core.io_handler import ImageLoader
from src.gui.app_window import AnalysisThread


def test_product_tracks_stationary_then_accelerating_thinned_source(app, tmp_path):
    """Selected frames are 8 apart; final per-source-frame motion exceeds search."""
    rng = np.random.default_rng(20261023)
    reference = cv2.GaussianBlur(
        rng.integers(0, 256, (230, 1100), dtype=np.uint8), (5, 5), .9)
    increments = [0] * 9 + [min(2 * i, 24) for i in range(1, 25)]
    shifts = np.cumsum(increments)
    assert len(shifts) == 33 and np.all(shifts[:9] == 0)
    assert np.all(np.diff(increments[9:21]) > 0)
    search = 5
    assert max(increments) > search
    folder = tmp_path / 'accelerating'
    folder.mkdir()
    for index, shift in enumerate(shifts):
        frame = cv2.warpAffine(reference, np.float32([[1, 0, shift], [0, 1, 0]]),
                               (1100, 230), flags=cv2.INTER_NEAREST)
        assert cv2.imwrite(str(folder / f'{index:03}.png'), frame)

    loader = ImageLoader.from_folder(str(folder), start=0, end=33, step=8)
    try:
        params = DICParameters(subset_size=21, step_size=20, search_range=search,
                               global_motion_comp=True, n_workers=1)
        thread = AnalysisThread(loader, params, roi=(80, 60, 160, 100))
        errors, done = [], []
        thread.error.connect(errors.append)
        thread.analysis_done.connect(done.append)
        # All feature tracking, source reading, and displacement calculations are
        # the product implementations. No fake tracker or supplied transform.
        thread.run()
        assert errors == [] and done == [True]
        assert len(thread.results) == 4
        selected = shifts[8::8]
        assert selected[0] == 0 and np.all(np.diff(selected) > search)
        for result, shift in zip(thread.results, selected):
            assert np.isfinite(result.displacements).all()
            assert np.max(np.abs(result.u - shift)) < .1
            assert np.max(np.abs(result.v)) < .1
            assert np.all(result.correlation > .99)
    finally:
        loader.close()
