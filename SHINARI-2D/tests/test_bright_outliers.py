"""Bright defect counts report source values without removing any pixels."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core.analysis_input import (
    bright_outlier_notice,
    count_bright_outliers,
    scan_bright_outliers,
)
from tests.native_input_support import unit_pattern_pair


ROI = (20, 20, 600, 440)
POINTS = [(40 + 37 * i, 40 + 37 * j) for j in range(5) for i in range(8)]


@pytest.fixture
def patterns():
    white = np.random.default_rng(20261010).standard_normal((480, 640))
    blurred = cv2.GaussianBlur(white, (0, 0), 1.5)
    sigma = float(blurred[20:460, 20:620].std())
    return white, blurred, sigma


def test_bright_outliers_clean_patterns(patterns):
    white, blurred, _ = patterns
    reference, _ = unit_pattern_pair(20261008, 640, 480, [(0.0, 0.0)])
    for source in (reference, blurred, white):
        assert count_bright_outliers(source.astype(np.float32), ROI)["count"] == 0


def test_bright_outliers_detects_injected_pixels(patterns):
    _, blurred, sigma = patterns
    for multiple, expected in ((20, 40), (3, 0)):
        image = blurred.copy()
        for x, y in POINTS:
            image[y, x] += multiple * sigma
        image = image.astype(np.float32)
        original = image.copy()
        image.flags.writeable = False
        assert count_bright_outliers(image, ROI)["count"] == expected
        np.testing.assert_array_equal(image, original)


def test_bright_outliers_degenerate(patterns):
    _, blurred, _ = patterns
    for image in (np.full((480, 640), 5.0, np.float32),
                  np.full((480, 640), np.nan, np.float32)):
        assert count_bright_outliers(image, ROI)["count"] == 0
    result = count_bright_outliers(blurred, (5000, 5000, 10, 10))
    assert result["count"] == 0
    assert result["region_xywh"] == [0, 0, 640, 480]


def test_scan_bright_outliers_frames(patterns):
    _, blurred, sigma = patterns
    frames = [blurred.astype(np.float32) for _ in range(7)]
    for x, y in POINTS[:5]:
        frames[3][y, x] += 20 * sigma
    originals = [frame.copy() for frame in frames]
    reads = []

    def read(index, *, mode):
        assert mode == "native"
        reads.append(index)
        return frames[index]

    loader = SimpleNamespace(total_frames=lambda: 7, get_analysis_frame=read)
    result = scan_bright_outliers(loader, ROI, "native")
    assert reads == [0, 3, 6]
    assert [frame["index"] for frame in result["frames"]] == reads
    assert result["max_count"] == 5
    assert result["max_count_index"] == 3
    assert result["max_count_threshold"] == result["frames"][1]["threshold"]
    for actual, original in zip(frames, originals):
        np.testing.assert_array_equal(actual, original)


def test_bright_outlier_notice_text():
    scan = {"max_count": 5, "max_count_index": 3,
            "max_count_threshold": 0.39618, "frames": []}
    notice = bright_outlier_notice(scan)
    assert "5 個" in notice
    assert "4 枚目" in notice
    assert "0.396" in notice
    assert notice.count("\n") == 1
    assert bright_outlier_notice({**scan, "max_count": 0}) == ""


@pytest.mark.parametrize("size", [0, 1, 2])
def test_scan_handles_short_empty_and_unreadable_sequences(size):
    reads = []

    def read(index, *, mode):
        reads.append(index)
        return None

    loader = SimpleNamespace(total_frames=lambda: size, get_analysis_frame=read)
    assert scan_bright_outliers(loader, ROI, "native") == {
        "frames": [], "max_count": 0, "max_count_index": None,
        "max_count_threshold": None,
    }
    assert reads == list(range(size))


def test_scan_ties_keep_first_selected_frame(patterns):
    _, blurred, sigma = patterns
    image = blurred.astype(np.float32)
    image[40, 40] += 20 * sigma
    loader = SimpleNamespace(total_frames=lambda: 7,
                             get_analysis_frame=lambda index, *, mode: image)
    result = scan_bright_outliers(loader, ROI, "native")
    assert result["max_count"] == 1
    assert result["max_count_index"] == 0
