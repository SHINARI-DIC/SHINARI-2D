"""Write rendered video frames and compute playback/export timing settings.

The caller supplies image arrays; this module does not render the GUI.
Use a context manager, or call ``close()`` when writing is complete::

    with VideoWriter(out_path, fps=30.0, frame_size=(1920, 1080)) as writer:
        for frame in frames_to_export:
            writer.write(frame)  # BGR uint8 array

Rate helpers share the nominal timing calculation between playback and export.
Actual playback also depends on rendering, encoding, and the video player.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.i18n import tr

logger = logging.getLogger(__name__)


# Default AVI codec; availability depends on the OpenCV video backend.
DEFAULT_FOURCC = "XVID"


class VideoWriterError(RuntimeError):
    """Raised when the writer cannot open or a closed writer is used."""


class VideoWriter:
    """Write frames through OpenCV after checking shape and dimensions.

    Parameters
    ----------
    out_path : str | Path
        Output file path. A ``.avi`` extension is recommended.
    fps : float
        Requested output frames per second. Use ``compute_export_params``
        for the GUI's speed and frame-step settings. Supported rates depend
        on the selected codec and video backend.
    frame_size : (width, height)
        Required dimensions in pixels. ``write()`` raises ``ValueError``
        if a frame does not match.
    fourcc : str
        Four-character codec identifier. Defaults to ``"XVID"`` for AVI.
    is_color : bool
        True for blue/green/red (BGR) arrays of shape (height, width, 3),
        False for grayscale arrays of shape (height, width).

    Raises
    ------
    VideoWriterError
        If the OpenCV writer cannot be opened.
    """

    def __init__(
        self,
        out_path: str | Path,
        fps: float,
        frame_size: Tuple[int, int],
        fourcc: str = DEFAULT_FOURCC,
        is_color: bool = True,
    ) -> None:
        self.out_path = Path(out_path)
        self.fps = float(fps)
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        self.fourcc_str = fourcc
        self.is_color = bool(is_color)
        self._writer: Optional[cv2.VideoWriter] = None
        self._frames_written = 0
        self._open()

    def _open(self) -> None:
        # Create the parent folder if it does not exist
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*self.fourcc_str)
        writer = cv2.VideoWriter(
            str(self.out_path),
            fourcc,
            self.fps,
            self.frame_size,
            self.is_color,
        )
        if not writer.isOpened():
            raise VideoWriterError(
                tr('VideoWriter open 失敗: path={out_path}, fourcc={fourcc_str}, fps={fps}, size={frame_size}').format(out_path=self.out_path, fourcc_str=self.fourcc_str, fps=self.fps, frame_size=self.frame_size)
            )
        self._writer = writer

    def write(self, frame: np.ndarray) -> None:
        """Submit one frame, raising ``ValueError`` for an incompatible shape.

        Supply uint8 intensities in [0, 255]. Other dtypes are cast to uint8
        without intensity rescaling or clipping.
        """
        if self._writer is None:
            raise VideoWriterError(tr("writer は既に close されています"))
        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError(tr('frame は ndarray である必要があります: {v}').format(v=type(frame)))
        if self.is_color:
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(
                    tr('BGR フレームを期待しましたが shape={shape}').format(shape=frame.shape)
                )
            h, w = frame.shape[:2]
        else:
            if frame.ndim != 2:
                raise ValueError(
                    tr('グレースケールフレームを期待しましたが shape={shape}').format(shape=frame.shape)
                )
            h, w = frame.shape
        if (w, h) != self.frame_size:
            raise ValueError(
                tr('フレームサイズが初期と異なります: 期待 {frame_size}, 実 {v}').format(frame_size=self.frame_size, v=(w, h))
            )
        # This wrapper sends 8-bit image data to the encoder.
        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8)
        self._writer.write(frame)
        self._frames_written += 1

    @property
    def frames_written(self) -> int:
        """Count frames submitted without an exception from the writer.

        This does not verify the encoded file by decoding it.
        """
        return self._frames_written

    def close(self) -> None:
        """Release the encoder; repeated calls have no effect."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


# ============================================================
# Export parameter computation
# ============================================================

# Default nominal frame-rate limit for GUI playback and video export.
DEFAULT_MAX_RATE_FPS = 60.0


def compute_playback_rate(
    base_fps: float,
    speed_multiplier: float,
    skip: int,
    max_rate_fps: float = DEFAULT_MAX_RATE_FPS,
) -> dict:
    """Compute a nominal output rate and source-frame step for playback/export.

    Parameters
    ----------
    base_fps : float
        Nominal base frame rate in frames per second. Raises ValueError if <= 0.
    speed_multiplier : float
        Playback speed multiplier. 1.0 = original speed, 2.0 = 2x speed,
        0.5 = half speed.
    skip : int
        User-specified frame skip (1 = every frame).
    max_rate_fps : float
        Upper bound on the nominal frames per second, shared by GUI playback
        and export. Defaults to ``DEFAULT_MAX_RATE_FPS``.

    Returns
    -------
    dict with keys:
      - out_fps: effective output fps (always kept at or below max_rate_fps)
      - effective_skip: number of frames to advance per tick
      - requested_skip: the user-specified skip
      - was_capped: whether the cap was applied
      - max_rate_fps: the requested rate limit
      - desired_out_fps: the ideal fps before capping (= base_fps x speed)

    The nominal content-speed multiplier is
    ``effective_skip * out_fps / base_fps = speed_multiplier * skip``.
    Above the rate limit, increase the integer frame step and compute the
    corresponding rate. Timer rounding, rendering delays, and finite-frame
    selection can make actual playback duration differ from this model.

    For example, 120 fps at speed 1 and skip 1 with a 60 fps limit gives
    ``effective_skip=2`` and ``out_fps=60``.
    """
    if base_fps <= 0:
        raise ValueError(tr('base_fps は正である必要があります: {base_fps}').format(base_fps=base_fps))
    if speed_multiplier <= 0:
        raise ValueError(
            tr('speed_multiplier は正である必要があります: {speed_multiplier}').format(speed_multiplier=speed_multiplier)
        )
    if skip < 1:
        raise ValueError(tr('skip は 1 以上である必要があります: {skip}').format(skip=skip))
    if max_rate_fps <= 0:
        raise ValueError(tr('max_rate_fps は正である必要があります: {max_rate_fps}').format(max_rate_fps=max_rate_fps))

    base_fps = float(base_fps)
    speed_multiplier = float(speed_multiplier)
    skip_req = max(1, int(skip))
    max_rate_fps = float(max_rate_fps)

    desired_out_fps = base_fps * speed_multiplier

    if desired_out_fps <= max_rate_fps:
        return {
            "out_fps": desired_out_fps,
            "effective_skip": skip_req,
            "requested_skip": skip_req,
            "was_capped": False,
            "max_rate_fps": max_rate_fps,
            "desired_out_fps": desired_out_fps,
        }
    # Round the frame step upward to keep the nominal rate within the limit.
    ideal_step = base_fps * speed_multiplier * skip_req / max_rate_fps
    effective_skip = max(skip_req, math.ceil(ideal_step))
    out_fps = base_fps * speed_multiplier * skip_req / effective_skip
    return {
        "out_fps": out_fps,
        "effective_skip": effective_skip,
        "requested_skip": skip_req,
        "was_capped": True,
        "max_rate_fps": max_rate_fps,
        "desired_out_fps": desired_out_fps,
    }


def predict_playback_duration(
    base_fps: float,
    speed_multiplier: float,
    skip: int,
    n_total_frames: int,
) -> float:
    """Estimate nominal playback duration in seconds.

    Divide the source-frame count by ``base_fps * speed_multiplier * skip``.
    This ignores rendering time, timer rounding, and integer output-frame
    selection. Return 0.0 for a nonpositive rate or speed; skip is at least one.
    """
    if base_fps <= 0 or speed_multiplier <= 0:
        return 0.0
    skip_req = max(1, int(skip))
    return float(n_total_frames) / (base_fps * speed_multiplier * skip_req)


def compute_export_params(
    base_fps: float,
    speed_multiplier: float,
    skip: int,
    frame_start: int,
    frame_end: int,
    max_out_fps: float = DEFAULT_MAX_RATE_FPS,
) -> dict:
    """Select source frames and a nominal frame rate for video export.

    ``base_fps``, ``speed_multiplier``, ``skip``, and ``max_out_fps`` follow
    ``compute_playback_rate``. Export the half-open integer frame range
    ``[frame_start, frame_end)`` at the returned ``effective_skip``.

    Return the playback-rate fields plus ``frame_indices``, ``n_frames``, and
    ``max_out_fps`` (an alias for ``max_rate_fps``). The nominal encoded duration
    is ``n_frames / out_fps``. Rounding up the number of selected frames can
    lengthen it by less than one output-frame period relative to the continuous
    duration model in ``predict_playback_duration``.
    """
    if frame_end <= frame_start:
        raise ValueError(tr('frame_end > frame_start が必要: {frame_start} → {frame_end}').format(frame_start=frame_start, frame_end=frame_end))
    # The shared rate helper checks rate, speed, frame step, and rate limit.
    rate = compute_playback_rate(
        base_fps=base_fps,
        speed_multiplier=speed_multiplier,
        skip=skip,
        max_rate_fps=max_out_fps,
    )
    indices = list(range(int(frame_start), int(frame_end), rate["effective_skip"]))
    return {
        **rate,
        "max_out_fps": rate["max_rate_fps"],  # alias kept for backward compatibility
        "frame_indices": indices,
        "n_frames": len(indices),
    }
