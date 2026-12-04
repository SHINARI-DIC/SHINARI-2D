"""Input ownership and numerical boundary checks for preprocessing."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from src.preprocess import batch, output_transaction as transactions
from src.preprocess.hardware import _env_float
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.stack_io import ImageStack, _imread_unchanged
from src.preprocess.steps import BCAdjustStep, CLAHEStep, I0CorrectionStep, TemporalAverageStep
from src.preprocess.steps.base import BackgroundImageMissingError
from src.preprocess.steps.fixed_pattern import FixedPatternRemovalStep


@pytest.mark.parametrize("window", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("mode", ["centered", "trailing"])
def test_temporal_windows_match_independent_means(window, mode):
    frames = np.arange(7, dtype=np.float32)[:, None, None] ** 2
    step = TemporalAverageStep(n_frames=window, mode=mode)
    expected = []
    for t in range(len(frames)):
        left = (window - 1) // 2 if mode == "centered" else window - 1
        right = window // 2 if mode == "centered" else 0
        expected.append(frames[max(0, t-left):min(len(frames), t+right+1)].mean(axis=0))
    streamed = []
    ProcessingPipeline([step]).apply_streaming_with_temporal(
        ImageStack(frames), on_frame=lambda i, frame, ctx: streamed.append(frame.copy())
    )
    np.testing.assert_allclose(step.apply(frames, {}), expected)
    np.testing.assert_allclose(streamed, expected)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_frame_does_not_contaminate_later_temporal_windows(bad):
    frames = np.arange(9, dtype=np.float32)[:, None, None]
    frames[2] = bad
    step = TemporalAverageStep(n_frames=3)
    actual = step.apply(frames, {})
    expected = np.stack([frames[max(0, t-1):t+2].mean(axis=0) for t in range(9)])
    np.testing.assert_allclose(actual, expected, equal_nan=True)
    assert np.isfinite(actual[4:]).all()


@pytest.mark.parametrize("params", [{"n_frames": 0}, {"mode": "unknown"}, {"weights": "unequal"}])
def test_invalid_temporal_settings_fail_before_reading_frames(params):
    with pytest.raises(ValueError):
        TemporalAverageStep.from_dict(params)
    pipeline = ProcessingPipeline([TemporalAverageStep(**params)])
    with pytest.raises(ValueError):
        pipeline.apply_streaming_with_temporal(
            ImageStack(np.ones((3, 2, 2), dtype=np.float32)),
            on_frame=lambda *_: pytest.fail("Invalid settings must not produce output"),
        )


def test_neighbors_are_used_only_by_first_temporal_step():
    frame = np.full((2, 2), 9, dtype=np.float32)
    ctx = {"_temporal_neighbors": [np.zeros_like(frame)]}
    pipeline = ProcessingPipeline([TemporalAverageStep(), TemporalAverageStep()])
    np.testing.assert_allclose(pipeline.apply_single(frame, ctx), 4.5)
    assert "_temporal_neighbors" not in ctx
    np.testing.assert_array_equal(frame, np.full((2, 2), 9))


def test_mapped_tiff_is_read_only_and_close_is_repeatable(tmp_path):
    path = tmp_path / "input.tif"
    original = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
    tifffile.imwrite(path, original, photometric="minisblack")
    stack = ImageStack.from_path(path)
    with pytest.raises(ValueError):
        stack.get_frame(0)[0, 0] = 99
    stack.close()
    stack.close()
    with pytest.raises(ValueError, match="closed"):
        stack.get_frame(0)
    np.testing.assert_array_equal(tifffile.imread(path), original)
    path.unlink()  # No open mapping prevents replacement on Windows.


def test_folder_image_and_i0_reject_multipage_tiff(tmp_path):
    path = tmp_path / "multiple.tif"
    tifffile.imwrite(path, np.ones((3, 2, 4), dtype=np.float32), photometric="minisblack")
    with pytest.raises(ValueError, match="one 2D frame"):
        _imread_unchanged(path)
    with pytest.raises(ValueError, match="one 2D frame"):
        I0CorrectionStep(bg_path=str(path)).apply(np.ones((2, 4)), {})


def test_i0_missing_background_has_actionable_error_type():
    with pytest.raises(BackgroundImageMissingError):
        I0CorrectionStep().apply(np.ones((2, 2)), {})


def test_i0_color_tiff_and_png_use_the_same_grayscale(tmp_path):
    import cv2
    rgb = np.zeros((4, 5, 3), dtype=np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 31, 79, 181
    tiff, png = tmp_path / "color.tif", tmp_path / "color.png"
    tifffile.imwrite(tiff, rgb, photometric="rgb")
    cv2.imencode(".png", rgb[..., ::-1])[1].tofile(png)
    image = np.full((4, 5), 100, dtype=np.float32)
    np.testing.assert_allclose(
        I0CorrectionStep(bg_path=str(tiff)).apply(image, {}),
        I0CorrectionStep(bg_path=str(png)).apply(image, {}),
    )


def test_display_measurement_uses_finite_pixels_and_rejects_empty_region():
    ctx = {}
    BCAdjustStep().apply(np.array([[np.nan, 3], [np.inf, 7]], dtype=np.float32), ctx)
    assert (ctx["bc_min"], ctx["bc_max"]) == (3, 7)
    with pytest.raises(ValueError, match="no finite"):
        BCAdjustStep().apply(np.full((2, 2), np.nan), {})


def test_clahe_does_not_turn_nan_into_valid_intensity_with_shared_range():
    image = np.ones((4, 4), dtype=np.float32)
    image[1, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        CLAHEStep().apply(image, {"clahe_range": (0, 2)})


def test_zero_mad_auto_inpaint_selects_only_nonzero_residuals():
    samples = np.ones((3, 15, 15), dtype=np.float32)
    roi = np.zeros((15, 15), dtype=bool)
    roi[5:10, 5:10] = True
    step = FixedPatternRemovalStep(threshold_sigma=3, threshold_dilate=0)
    assert not step.detect_contam_mask(samples, roi).any()
    samples[:, 7, 7] = 10
    mask = step.detect_contam_mask(samples, roi)
    assert mask.sum() == 1 and mask[7, 7]
    step.threshold_sigma = 0
    np.testing.assert_array_equal(step.detect_contam_mask(samples, roi), roi)


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "0", "invalid"])
def test_invalid_memory_override_uses_default(monkeypatch, value):
    monkeypatch.setenv("SHINARI_PREPROCESS_PER_JOB_GB", value)
    assert _env_float("SHINARI_PREPROCESS_PER_JOB_GB", 2.0) == 2.0


@pytest.mark.parametrize("recursive", [False, True])
def test_batch_discovery_excludes_its_output_tree(tmp_path, recursive):
    source, output = tmp_path / "source", tmp_path / "processed"
    source.mkdir()
    output.mkdir()
    for folder in (source, output):
        tifffile.imwrite(folder / "Img000.tif", np.ones((2, 2), dtype=np.float32))
    tasks = batch.discover_subfolders_with_tifs(tmp_path, output, recursive=recursive)
    assert [task.input_path for task in tasks] == [source]


def test_malformed_transaction_utf8_is_a_recovery_error(tmp_path):
    (tmp_path / "transaction.json").write_bytes(b"\xff")
    with pytest.raises(transactions.OutputTransactionRecoveryError):
        transactions._load_journal(tmp_path)


@pytest.mark.parametrize("version", [True, "1", [], None])
def test_transaction_schema_rejects_noninteger_types(tmp_path, version):
    workspace = tmp_path / (".shinari-output-transaction-" + "a" * 32)
    with pytest.raises(transactions.OutputTransactionRecoveryError, match="version"):
        transactions._validate_journal(tmp_path, workspace, {"schema_version": version})


def test_group_rollback_preserves_first_failure_and_attempts_all_members():
    visited = []
    original = ValueError("publish failed")
    class Member:
        def __init__(self, name, fail): self.name, self.fail = name, fail
        def publish_pending(self):
            if self.fail: raise original
        def __exit__(self, exc_type, exc, tb):
            visited.append((self.name, exc))
            raise OSError("rollback failed")
    group = transactions.OutputTransactionGroup.__new__(transactions.OutputTransactionGroup)
    group._transactions = [Member("first", False), Member("second", True)]
    with pytest.raises(ValueError) as raised:
        group.commit()
    assert raised.value is original
    assert visited == [("second", original), ("first", original)]
    assert any("rollback" in note for note in original.__notes__)
