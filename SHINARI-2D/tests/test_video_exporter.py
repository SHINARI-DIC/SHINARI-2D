"""Tests for video export.

Checks nominal playback/export parameters and the VideoWriter wrapper with
synthetic NumPy arrays. No GUI is launched; file-writing tests require an
OpenCV backend with the configured AVI codec.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.video_exporter import (
    VideoWriter,
    VideoWriterError,
    compute_export_params,
    compute_playback_rate,
    predict_playback_duration,
)


# ============================================================
# compute_export_params
# ============================================================

def test_compute_export_params_basic_capped():
    """With speed=10, skip=20, desired_out_fps=300 > 60 (cap).
    The cap clamps out_fps<=60 and effective_skip is increased automatically.
    The nominal export duration is compared with the continuous timing model."""
    p = compute_export_params(
        base_fps=30.0, speed_multiplier=10.0, skip=20,
        frame_start=0, frame_end=1000,
    )
    # cap applied
    assert p["was_capped"] is True
    assert p["out_fps"] <= 60.0 + 1e-9  # nominal rate is bounded by the cap
    assert p["max_out_fps"] == 60.0
    assert p["desired_out_fps"] == 300.0
    assert p["requested_skip"] == 20
    # effective_skip = ceil(30x10x20/60) = 100
    assert p["effective_skip"] == 100
    assert p["n_frames"] == 10
    # nominal durations: model = 1000/(30x10x20), export = n_frames/out_fps
    gui_dur = 1000 / (30 * 10 * 20)
    avi_dur = p["n_frames"] / p["out_fps"]
    assert abs(gui_dur - avi_dur) < 0.01


def test_compute_export_params_within_cap():
    """No adjustment is made when desired_out_fps is already within the cap (was_capped=False)."""
    p = compute_export_params(
        base_fps=30.0, speed_multiplier=2.0, skip=1,
        frame_start=0, frame_end=300,
    )
    assert p["was_capped"] is False
    assert p["out_fps"] == 60.0  # 30 x 2 = 60
    assert p["effective_skip"] == 1
    assert p["n_frames"] == 300


def test_compute_export_params_speed_1_skip_1_within_cap():
    """When every frame is output as-is -> same as the original video duration (within the cap)."""
    p = compute_export_params(
        base_fps=60.0, speed_multiplier=1.0, skip=1,
        frame_start=100, frame_end=200,
    )
    assert p["out_fps"] == 60.0
    assert p["n_frames"] == 100
    assert p["frame_indices"] == list(range(100, 200))
    assert p["was_capped"] is False


def test_compute_export_params_high_source_fps_capped():
    """With a high-fps source (e.g. a 2000fps camera) and speed=10 -> the cap
    clamps the output to <= 60fps.
    The nominal export duration approximates the continuous timing model."""
    p = compute_export_params(
        base_fps=2000.0, speed_multiplier=10.0, skip=1,
        frame_start=0, frame_end=1000,
    )
    assert p["was_capped"] is True
    assert p["out_fps"] <= 60.0 + 1e-9
    # effective_skip = ceil(2000x10x1/60) = 334
    assert p["effective_skip"] == 334
    # range(0, 1000, 334) selects three source frames
    assert p["n_frames"] == 3
    # continuous nominal duration = 1000/(2000x10) = 0.05 s
    gui_dur = 1000 / (2000 * 10)
    avi_dur = p["n_frames"] / p["out_fps"]
    # allow some drift from integer rounding, but within 0.02s
    assert abs(gui_dur - avi_dur) < 0.02


def test_compute_export_params_high_speed_high_skip_capped():
    """speed 100 + skip 100 + 9000 frames -> after the cap, <= 60fps."""
    p = compute_export_params(
        base_fps=30.0, speed_multiplier=100.0, skip=100,
        frame_start=0, frame_end=9000,
    )
    assert p["was_capped"] is True
    assert p["out_fps"] <= 60.0 + 1e-9
    # effective_skip = ceil(30x100x100/60) = 5000
    assert p["effective_skip"] == 5000
    # n_frames = range(0, 9000, 5000) = [0, 5000] -> 2
    assert p["n_frames"] == 2


def test_compute_export_params_custom_max_out_fps():
    """Raising max_out_fps relaxes the cap accordingly."""
    # with cap=300, desired_out_fps=300 stays within the cap
    p = compute_export_params(
        base_fps=30.0, speed_multiplier=10.0, skip=20,
        frame_start=0, frame_end=1000,
        max_out_fps=300.0,
    )
    assert p["was_capped"] is False
    assert p["out_fps"] == 300.0
    assert p["effective_skip"] == 20
    assert p["n_frames"] == 50


def test_compute_export_params_returns_metadata():
    """Returns the documented export-parameter metadata keys."""
    p = compute_export_params(
        base_fps=30.0, speed_multiplier=2.0, skip=1,
        frame_start=0, frame_end=100,
    )
    for k in ("out_fps", "frame_indices", "n_frames",
              "effective_skip", "requested_skip", "was_capped",
              "max_out_fps", "desired_out_fps"):
        assert k in p, f"missing key: {k}"


def test_compute_export_params_invalid_inputs():
    with pytest.raises(ValueError):
        compute_export_params(base_fps=0, speed_multiplier=1, skip=1,
                              frame_start=0, frame_end=10)
    with pytest.raises(ValueError):
        compute_export_params(base_fps=30, speed_multiplier=0, skip=1,
                              frame_start=0, frame_end=10)
    with pytest.raises(ValueError):
        compute_export_params(base_fps=30, speed_multiplier=1, skip=0,
                              frame_start=0, frame_end=10)
    with pytest.raises(ValueError):
        # frame_end <= frame_start
        compute_export_params(base_fps=30, speed_multiplier=1, skip=1,
                              frame_start=10, frame_end=10)
    with pytest.raises(ValueError):
        # max_out_fps must be > 0
        compute_export_params(base_fps=30, speed_multiplier=1, skip=1,
                              frame_start=0, frame_end=10, max_out_fps=0)


# ============================================================
# compute_playback_rate / predict_playback_duration
#   Shared nominal-rate calculation for playback and export
# ============================================================

class TestComputePlaybackRate:
    """Unit tests for the shared helper compute_playback_rate."""

    def test_within_cap_no_change(self):
        """Within the cap, out_fps = base x speed, effective_skip = skip."""
        r = compute_playback_rate(base_fps=30.0, speed_multiplier=2.0,
                                  skip=1, max_rate_fps=60.0)
        assert r["was_capped"] is False
        assert r["out_fps"] == 60.0
        assert r["effective_skip"] == 1
        assert r["desired_out_fps"] == 60.0

    def test_capped_high_source_fps(self):
        """High-fps source: 2000fps x 1x -> capped -> out_fps<=60, skip increases automatically."""
        r = compute_playback_rate(base_fps=2000.0, speed_multiplier=1.0,
                                  skip=1, max_rate_fps=60.0)
        assert r["was_capped"] is True
        assert r["out_fps"] <= 60.0 + 1e-9
        # ceil(2000 / 60) = 34
        assert r["effective_skip"] == 34
        # effective playback multiplier = effective_skip x out_fps / base_fps ~ 1.0
        eff_rate = r["effective_skip"] * r["out_fps"] / 2000.0
        assert abs(eff_rate - 1.0) < 0.05

    def test_slow_motion_speed_below_1(self):
        """At speed=0.4, the nominal content-speed multiplier is approximately 0.4."""
        r = compute_playback_rate(base_fps=2000.0, speed_multiplier=0.4,
                                  skip=1, max_rate_fps=60.0)
        # desired = 800, > 60 (cap)
        assert r["was_capped"] is True
        # ceil(2000 x 0.4 / 60) = 14
        assert r["effective_skip"] == 14
        # effective multiplier ~ 0.4
        eff_rate = r["effective_skip"] * r["out_fps"] / 2000.0
        assert abs(eff_rate - 0.4) < 0.05

    def test_validation(self):
        with pytest.raises(ValueError):
            compute_playback_rate(base_fps=0, speed_multiplier=1, skip=1)
        with pytest.raises(ValueError):
            compute_playback_rate(base_fps=30, speed_multiplier=0, skip=1)
        with pytest.raises(ValueError):
            compute_playback_rate(base_fps=30, speed_multiplier=1, skip=0)
        with pytest.raises(ValueError):
            compute_playback_rate(base_fps=30, speed_multiplier=1, skip=1,
                                  max_rate_fps=0)


class TestPredictPlaybackDuration:
    """Unit tests for predicted nominal playback duration in seconds."""

    def test_realtime_default_speed(self):
        """speed=1, skip=1: nominal duration equals the source-frame duration."""
        # 2000fps x 1 second = 2000 frames, speed=1 -> 1.0 sec
        d = predict_playback_duration(base_fps=2000.0, speed_multiplier=1.0,
                                      skip=1, n_total_frames=2000)
        assert abs(d - 1.0) < 0.001

    def test_slowdown_four_seconds_to_ten(self):
        """High-frame-rate example: predict ten seconds for four seconds of source frames.
        speed = 4/10 = 0.4"""
        d = predict_playback_duration(base_fps=2000.0, speed_multiplier=0.4,
                                      skip=1, n_total_frames=8000)
        assert abs(d - 10.0) < 0.001

    def test_speedup_10x_compresses_duration(self):
        """speed=10: predict 0.2 seconds for two seconds of source frames."""
        d = predict_playback_duration(base_fps=2000.0, speed_multiplier=10.0,
                                      skip=1, n_total_frames=4000)
        assert abs(d - 0.2) < 0.001

    def test_skip_also_compresses(self):
        """skip=10: predicted duration is 1/10 of the source-frame duration."""
        d = predict_playback_duration(base_fps=30.0, speed_multiplier=1.0,
                                      skip=10, n_total_frames=300)
        # 300/(30×1×10) = 1.0
        assert abs(d - 1.0) < 0.001

    def test_invalid_returns_zero(self):
        assert predict_playback_duration(0, 1, 1, 100) == 0.0
        assert predict_playback_duration(30, 0, 1, 100) == 0.0


class TestNominalPlaybackExportConsistency:
    """Compare shared nominal rate settings and modelled export durations.

    These tests do not measure GUI timer intervals or rendering time."""

    def test_playback_and_export_helpers_return_same_rate(self):
        """Calling compute_playback_rate and compute_export_params with the
        same parameters yields matching out_fps and effective_skip."""
        common = dict(base_fps=2000.0, speed_multiplier=10.0, skip=1)
        rate = compute_playback_rate(**common, max_rate_fps=60.0)
        export = compute_export_params(
            **common, frame_start=0, frame_end=8000, max_out_fps=60.0,
        )
        assert rate["out_fps"] == export["out_fps"]
        assert rate["effective_skip"] == export["effective_skip"]
        assert rate["was_capped"] == export["was_capped"]

    def test_predicted_duration_approximates_nominal_export_duration(self):
        """Predicted nominal duration approximates n_frames/out_fps within tolerance."""
        scenarios = [
            # (base_fps, speed, skip, total_frames)
            (2000.0, 1.0, 1, 8000),    # real-time, 4 seconds
            (2000.0, 0.4, 1, 8000),    # slow motion, 10 seconds
            (2000.0, 10.0, 1, 8000),   # 10x, 0.4 seconds
            (30.0, 2.0, 1, 300),       # 2x speed, 5 seconds
            (60.0, 0.5, 1, 600),       # slow motion, 20 seconds
        ]
        for base_fps, speed, skip, total in scenarios:
            gui_dur = predict_playback_duration(base_fps, speed, skip, total)
            params = compute_export_params(
                base_fps=base_fps, speed_multiplier=speed, skip=skip,
                frame_start=0, frame_end=total, max_out_fps=60.0,
            )
            avi_dur = params["n_frames"] / params["out_fps"]
            # allow integer-frame rounding error (looser for small cases)
            allowed_err = max(0.05, gui_dur * 0.05)
            assert abs(gui_dur - avi_dur) <= allowed_err, (
                f"nominal durations differ: base={base_fps}, speed={speed}, skip={skip}, "
                f"total={total}: GUI={gui_dur}, AVI={avi_dur}"
            )


# ============================================================
# VideoWriter (actually writes to disk)
# ============================================================

def _make_synthetic_bgr(h: int = 64, w: int = 48, n: int = 10):
    """A blue/green/red (BGR) frame sequence with a moving rectangle."""
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    for k in range(n):
        f = base.copy()
        # Move the rectangle position each frame -> visible motion
        x = (k * 5) % (w - 10)
        cv2.rectangle(f, (x, 10), (x + 10, 30), (0, 255, 0), -1)
        yield f


def _fake_cv_writer(monkeypatch):
    class Writer:
        def isOpened(self):
            return True
        def write(self, _frame):
            pass
        def release(self):
            pass
    monkeypatch.setattr(cv2, "VideoWriter", lambda *_args, **_kwargs: Writer())


@pytest.mark.codec
def test_video_writer_writes_avi(tmp_path):
    out = tmp_path / "out.avi"
    frames = list(_make_synthetic_bgr(h=80, w=60, n=15))
    h, w = frames[0].shape[:2]
    with VideoWriter(str(out), fps=30.0, frame_size=(w, h)) as writer:
        for f in frames:
            writer.write(f)
        assert writer.frames_written == 15
    assert out.exists()
    assert out.stat().st_size > 0


@pytest.mark.codec
def test_video_writer_context_manager_closes_on_exit(tmp_path):
    out = tmp_path / "ctx.avi"
    frames = list(_make_synthetic_bgr(n=3))
    h, w = frames[0].shape[:2]
    with VideoWriter(str(out), fps=10.0, frame_size=(w, h)) as writer:
        for f in frames:
            writer.write(f)
    # writing again after close is rejected
    with pytest.raises(VideoWriterError):
        writer.write(frames[0])


def test_video_writer_size_mismatch_raises(tmp_path, monkeypatch):
    _fake_cv_writer(monkeypatch)
    out = tmp_path / "size.avi"
    with VideoWriter(str(out), fps=30.0, frame_size=(60, 80)) as writer:
        # same size is OK
        ok = np.zeros((80, 60, 3), dtype=np.uint8)
        writer.write(ok)
        # a different size is rejected
        bad = np.zeros((40, 60, 3), dtype=np.uint8)
        with pytest.raises(ValueError):
            writer.write(bad)


@pytest.mark.codec
def test_video_writer_creates_parent_dirs(tmp_path):
    """The parent folder is created automatically even if it doesn't exist."""
    out = tmp_path / "nested" / "deeply" / "video.avi"
    assert not out.parent.exists()
    with VideoWriter(str(out), fps=30.0, frame_size=(40, 40)) as writer:
        writer.write(np.zeros((40, 40, 3), dtype=np.uint8))
    assert out.exists()
    assert out.parent.is_dir()


@pytest.mark.codec
def test_video_writer_not_color_grayscale(tmp_path):
    """Writes grayscale frames when is_color=False."""
    out = tmp_path / "gray.avi"
    with VideoWriter(str(out), fps=30.0, frame_size=(60, 80),
                     is_color=False) as writer:
        gray = np.full((80, 60), 128, dtype=np.uint8)
        writer.write(gray)
        assert writer.frames_written == 1


def test_video_writer_rejects_color_for_grayscale(tmp_path, monkeypatch):
    """Passing a BGR frame with is_color=False raises ValueError."""
    _fake_cv_writer(monkeypatch)
    out = tmp_path / "g_err.avi"
    with VideoWriter(str(out), fps=30.0, frame_size=(40, 40),
                     is_color=False) as writer:
        with pytest.raises(ValueError):
            writer.write(np.zeros((40, 40, 3), dtype=np.uint8))


def test_video_writer_rejects_grayscale_for_color(tmp_path, monkeypatch):
    """Passing a grayscale frame with is_color=True raises ValueError."""
    _fake_cv_writer(monkeypatch)
    out = tmp_path / "c_err.avi"
    with VideoWriter(str(out), fps=30.0, frame_size=(40, 40)) as writer:
        with pytest.raises(ValueError):
            writer.write(np.zeros((40, 40), dtype=np.uint8))


@pytest.mark.codec
def test_video_writer_speed_skip_combined(tmp_path):
    """User scenario: speed 10x + skip 20 + 1000 frames @ 30fps source
    -> the cap clamps to 60fps, effective_skip=100, n_frames=10.
    The writer submits the selected frames at the nominal export rate."""
    p = compute_export_params(
        base_fps=30.0, speed_multiplier=10.0, skip=20,
        frame_start=0, frame_end=1000,
    )
    out = tmp_path / "speed_skip.avi"
    h, w = 32, 48
    with VideoWriter(str(out), fps=p["out_fps"], frame_size=(w, h)) as writer:
        for idx in p["frame_indices"]:
            f = np.full((h, w, 3), idx % 256, dtype=np.uint8)
            writer.write(f)
        assert writer.frames_written == 10
    assert out.exists()
    # read back and verify
    cap = cv2.VideoCapture(str(out))
    try:
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        # OpenCV's frame count has some slack, and fps is also approximate
        assert n_frames >= 9
        assert abs(fps - 60.0) < 5.0  # near the 60fps cap
    finally:
        cap.release()


def test_video_writer_capped_nominal_duration_matches_model():
    """After capping, compare nominal export and continuous model durations.
    Example: base_fps=2000 and speed=5; no GUI timing is measured."""
    p = compute_export_params(
        base_fps=2000.0, speed_multiplier=5.0, skip=1,
        frame_start=0, frame_end=4000,  # 2 seconds original
    )
    # continuous nominal duration = 4000 / (2000 x 5 x 1) = 0.4 s
    gui_dur = 4000 / (2000 * 5)
    avi_dur = p["n_frames"] / p["out_fps"]
    assert abs(gui_dur - avi_dur) < 0.05  # allow integer-rounding error


@pytest.mark.codec
def test_video_writer_uint16_converted_to_uint8(tmp_path):
    """The writer accepts uint16 values representable in uint8 by casting."""
    out = tmp_path / "u16.avi"
    with VideoWriter(str(out), fps=30.0, frame_size=(40, 40)) as writer:
        f16 = np.full((40, 40, 3), 200, dtype=np.uint16)
        writer.write(f16)  # passes without raising
        assert writer.frames_written == 1
