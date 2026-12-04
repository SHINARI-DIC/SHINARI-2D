"""Basic DIC, export, and image-loading checks with generated inputs.

Run with the environment created by setup.bat, after adding the test
dependency (PowerShell, repository root):
    & "$env:LOCALAPPDATA/SHINARI-2D/venv/Scripts/python.exe" -m pip install -r requirements-test.txt
    & "$env:LOCALAPPDATA/SHINARI-2D/venv/Scripts/python.exe" -m pytest tests/test_basic.py -v
The complete suite is run with scripts/run_tests.ps1.
"""

import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, DICResult, RetiredDICMethodError


def _synthetic_pair(shift_x: int = 3, shift_y: int = 2, size: int = 200):
    """Return a seeded random image and its integer-translated counterpart."""
    rng = np.random.default_rng(42)
    ref = (rng.random((size, size)) * 255).astype(np.uint8)
    # Deformed image: rigid-body translation
    import cv2
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    cur = cv2.warpAffine(ref, M, (size, size))
    return ref, cur


class TestDICParameters:
    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="method="):
            DICParameters(method="invalid")

    def test_even_subset_autocorrected(self):
        p = DICParameters(subset_size=20)
        assert p.subset_size == 21

    def test_default_method(self):
        assert DICParameters().method == "TplMatch"


class TestOpenCVBackend:
    def test_tplmatch_detects_shift(self):
        ref, cur = _synthetic_pair(shift_x=5, shift_y=3)
        engine = DICEngine(DICParameters(method="TplMatch", subset_size=21, step_size=20, search_range=15))
        engine.set_reference_image(ref)
        result = engine.process_frame(cur)

        assert isinstance(result, DICResult)
        # Each displacement component at the central grid point must have error < 2 px.
        u_center = result.u[result.u.shape[0] // 2, result.u.shape[1] // 2]
        v_center = result.v[result.v.shape[0] // 2, result.v.shape[1] // 2]
        assert abs(u_center - 5) < 2, f"Expected U displacement 5, measured {u_center:.2f}"
        assert abs(v_center - 3) < 2, f"Expected V displacement 3, measured {v_center:.2f}"

    def test_retired_opticalflow_cannot_start_new_analysis(self):
        with pytest.raises(RetiredDICMethodError):
            DICEngine(DICParameters(method="OpticalFlow", subset_size=21, step_size=20))

    def test_roi_too_small_raises(self):
        ref = np.zeros((50, 50), dtype=np.uint8)
        engine = DICEngine(DICParameters(subset_size=31, search_range=20))
        with pytest.raises(ValueError):
            engine.set_reference_image(ref, roi=(0, 0, 30, 30))

    def test_subset_grid_first_row_and_minimum_vertical_coverage(self):
        """Check the first row and minimum vertical coverage of the subset grid."""
        H, W = 300, 1200
        rng = np.random.default_rng(0)
        ref = (rng.random((H, W)) * 255).astype(np.uint8)
        # Use an offset ROI and a search range larger than the subset margin.
        p = DICParameters(method="TplMatch", subset_size=17, step_size=5,
                          search_range=35)
        eng = DICEngine(p); eng.set_reference_image(ref, roi=(140, 82, 1000, 120))
        backend = eng._backend
        poi = backend._poi
        half = 17 // 2  # 8

        # The half-open y range is [90, 194); a 5-pixel step reaches y=190.
        assert int(poi[:, 1].min()) == 82 + half
        assert int(poi[:, 1].max()) >= 82 + 120 - half - p.step_size  # >= 189
        # About 21 rows fit this span; the assertion allows one fewer row.
        rows = backend._grid_shape[0]
        assert rows >= 20, (
            f"Expected ~21 rows for ROI height 120, subset 17, step 5, got {rows}"
        )

    def test_result_shapes_consistent(self):
        ref, cur = _synthetic_pair()
        params = DICParameters(step_size=15)
        engine = DICEngine(params)
        engine.set_reference_image(ref)
        result = engine.process_frame(cur)

        assert result.exx.shape == result.eyy.shape == result.exy.shape
        assert result.grid_x.shape == result.grid_y.shape
        assert result.correlation.shape == result.exx.shape


class TestResultExporter:
    def test_csv_export(self, tmp_path):
        from src.core.io_handler import ResultExporter
        ref, cur = _synthetic_pair()
        engine = DICEngine()
        engine.set_reference_image(ref)
        results = [engine.process_frame(cur)]

        exporter = ResultExporter(str(tmp_path))
        path = exporter.to_csv(results)
        assert path.exists()
        assert path.stat().st_size > 0

    def test_numpy_export(self, tmp_path):
        from src.core.io_handler import ResultExporter
        ref, cur = _synthetic_pair()
        engine = DICEngine()
        engine.set_reference_image(ref)
        results = [engine.process_frame(cur)]

        exporter = ResultExporter(str(tmp_path))
        path = exporter.to_numpy(results)
        assert path.exists()
        with np.load(str(path)) as data:
            assert "exx" in data


class TestImageLoader:
    def test_load_from_folder(self, tmp_path):
        """Write PNGs to a temp folder and test sequence loading."""
        import cv2
        rng = np.random.default_rng(0)
        for i in range(5):
            img = (rng.random((64, 64)) * 255).astype(np.uint8)
            cv2.imwrite(str(tmp_path / f"frame_{i:04d}.png"), img)

        from src.core.io_handler import ImageLoader
        loader = ImageLoader.from_folder(str(tmp_path))
        frames = loader.load_frames_list()
        assert len(frames) == 5
        assert frames[0].shape[:2] == (64, 64)

    def test_float_tiff_uses_embedded_display_range(self, tmp_path):
        """Use embedded display limits instead of automatic percentiles."""
        import json
        import tifffile
        from src.core.io_handler import ImageLoader

        rng = np.random.default_rng(0)
        frame = (rng.random((20, 20)).astype(np.float32) * 0.2 + 0.2)
        frame[0, 0] = 9.0  # Value above the embedded upper limit.
        desc = json.dumps({"shinari_display_min": 0.2, "shinari_display_max": 0.4})
        folder = tmp_path / "emb"
        folder.mkdir()
        for i in range(2):
            tifffile.imwrite(
                str(folder / f"Img{i:06d}.tif"), frame,
                description=desc, photometric="minisblack",
            )

        loader = ImageLoader.from_folder(str(folder))
        lo, hi = loader._get_float_display_range(frame)
        assert abs(lo - 0.2) < 1e-6 and abs(hi - 0.4) < 1e-6
        # Check uint8 conversion against the embedded limits, including clipping.
        u8 = loader.get_frame(0)
        expected = np.clip((frame - 0.2) / (0.4 - 0.2) * 255.0, 0, 255).astype(np.uint8)
        assert u8 is not None
        assert np.array_equal(u8, expected)

    def test_float_tiff_reads_legacy_display_keys(self, tmp_path):
        """Read display limits from the supported legacy TIFF metadata keys."""
        import json
        import tifffile
        from src.core.io_handler import ImageLoader

        frame = np.linspace(0.2, 0.4, 400, dtype=np.float32).reshape(20, 20)
        # Read the supported legacy sidic_* TIFF display-range keys.
        legacy_prefix = "sidic"
        desc = json.dumps({
            f"{legacy_prefix}_display_min": 0.2,
            f"{legacy_prefix}_display_max": 0.4,
        })
        folder = tmp_path / "legacy"
        folder.mkdir()
        tifffile.imwrite(
            str(folder / "Img000000.tif"), frame,
            description=desc, photometric="minisblack",
        )
        loader = ImageLoader.from_folder(str(folder))
        rng = loader._get_float_display_range(frame)
        assert rng is not None
        lo, hi = rng
        assert abs(lo - 0.2) < 1e-6 and abs(hi - 0.4) < 1e-6

    def test_float_tiff_fallback_percentile_without_metadata(self, tmp_path):
        """Use the 1st and 99th percentiles when TIFF display limits are absent."""
        import tifffile
        from src.core.io_handler import ImageLoader

        rng = np.random.default_rng(1)
        frame = rng.random((20, 20)).astype(np.float32)
        folder = tmp_path / "noemb"
        folder.mkdir()
        tifffile.imwrite(
            str(folder / "Img000000.tif"), frame, photometric="minisblack",
        )
        loader = ImageLoader.from_folder(str(folder))
        lo, hi = loader._get_float_display_range(frame)
        exp_lo = float(np.percentile(frame.ravel(), 1.0))
        exp_hi = float(np.percentile(frame.ravel(), 99.0))
        assert abs(lo - exp_lo) < 1e-4 and abs(hi - exp_hi) < 1e-4

    @staticmethod
    def _write_png_folder(folder, count):
        import cv2
        folder.mkdir(exist_ok=True)
        for i in range(count):
            img = np.full((16, 16), 30 * (i + 1), dtype=np.uint8)
            cv2.imwrite(str(folder / f"frame_{i:04d}.png"), img)

    @staticmethod
    def _write_avi(path, count):
        import cv2
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (32, 32), isColor=True)
        if not writer.isOpened():
            pytest.skip("Motion-JPEG AVI encoder is not available in this OpenCV build")
        try:
            for i in range(count):
                gray = np.full((32, 32), 20 + 40 * i, np.uint8)
                writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        finally:
            writer.release()

    @pytest.mark.parametrize("step", [0, -2])
    def test_folder_step_below_one_is_treated_as_one(self, tmp_path, step):
        """A step below 1 reads every frame, as get_frame() and total_frames() do."""
        from src.core.io_handler import ImageLoader
        self._write_png_folder(tmp_path, 4)

        loader = ImageLoader.from_folder(str(tmp_path), step=step)
        try:
            assert loader.total_frames() == 4
            assert len(loader.load_frames_list()) == 4
        finally:
            loader.close()

    @pytest.mark.parametrize("step", [0, -2])
    def test_video_step_below_one_is_treated_as_one(self, tmp_path, step):
        """A step below 1 still stops at end, as total_frames() reports.

        The clip is longer than end so that reading on to the end of the file
        (step 0 never advances, a negative step goes backwards) shows up as
        extra frames instead of passing by accident.
        """
        from src.core.io_handler import ImageLoader
        path = tmp_path / "clip.avi"
        self._write_avi(path, 6)

        loader = ImageLoader(str(path), start=0, end=3, step=step)
        try:
            frames = list(loader.frames())
            assert len(frames) == loader.total_frames() == 3
        finally:
            loader.close()

    def test_video_iteration_releases_capture_when_closed_early(self, tmp_path, monkeypatch):
        """Stopping after the first frame still releases the VideoCapture."""
        import cv2
        from src.core.io_handler import ImageLoader
        path = tmp_path / "clip.avi"
        self._write_avi(path, 4)
        real_capture = cv2.VideoCapture
        opened = []

        class _SpyCapture:
            def __init__(self, *args):
                self._cap = real_capture(*args)
                self.released = False
                opened.append(self)

            def __getattr__(self, name):
                return getattr(self._cap, name)

            def release(self):
                self.released = True
                self._cap.release()

        loader = ImageLoader(str(path))
        try:
            monkeypatch.setattr(cv2, "VideoCapture", _SpyCapture)
            frames = loader.frames()
            assert next(frames) is not None
            assert opened and not opened[0].released
            frames.close()
            assert opened[0].released
        finally:
            monkeypatch.setattr(cv2, "VideoCapture", real_capture)
            loader.close()

    @pytest.mark.parametrize("count, expect_error", [(3, False), (1, True)])
    def test_load_test_frames_always_closes_loader(
        self, tmp_path, monkeypatch, count, expect_error,
    ):
        from src.core.io_handler import ImageLoader, load_test_frames
        self._write_png_folder(tmp_path, count)
        closed = []
        real_close = ImageLoader.close

        def _spy_close(self):
            closed.append(self)
            real_close(self)

        monkeypatch.setattr(ImageLoader, "close", _spy_close)
        # Rule out the finalizer, so only an explicit close() is counted.
        monkeypatch.setattr(ImageLoader, "__del__", lambda self: None)
        if expect_error:
            with pytest.raises(ValueError):
                load_test_frames(str(tmp_path), n=2)
        else:
            ref, tests = load_test_frames(str(tmp_path), n=2)
            assert ref.shape[:2] == (16, 16) and len(tests) == 2
        assert len(closed) == 1
