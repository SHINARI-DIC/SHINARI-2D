"""Build reference images by averaging selected input frames.

For a stationary signal with independent, zero-mean noise of equal variance,
averaging N frames reduces the noise standard deviation by a factor of sqrt(N).
Motion or correlated noise can limit the benefit; no input-specific gain is
measured here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from src.core.io_handler import ImageLoader, read_analysis_frame
from src.i18n import tr

logger = logging.getLogger(__name__)


# ============================================================
# Configuration dataclass
# ============================================================

@dataclass
class ReferenceFrameConfig:
    """Reference-frame generation configuration.

    Range mode (``use_range=True``) selects frames from the original input
    or a separate source, independently of the analysis range. Count mode
    (``use_range=False``) selects ``n_frames`` frames from the analysis loader,
    starting at ``start_offset``. A one-frame selection returns that frame
    converted to float32.

    Attributes
    ----------
    enabled : bool
        When True, build a custom reference. When False, the caller uses
        the loader's first frame directly as the reference.
    n_frames : int
        Number of frames to average in count mode (>= 1).
    start_offset : int
        Zero-based index in the analysis loader at which averaging starts
        in count mode. The loader's range and step have already been applied.
    use_range : bool
        True selects range mode.
    source_path : Optional[str]
        Reference source for range mode. Uses the same source as the
        analysis if None.
    ref_start : int
        Start index of the reference frame range in range mode
        (0-based, >= 0).
    ref_end : Optional[int]
        End index of the reference frame range in range mode (exclusive,
        Python-slice style). The constructor uses None for the end; from_dict
        also converts negative saved values to None for legacy compatibility.
    ref_step : int
        Reference frame step in range mode (>= 1).
    """

    enabled: bool = False
    n_frames: int = 10
    start_offset: int = 0
    # Range mode (explicit reference source + range)
    use_range: bool = False
    source_path: Optional[str] = None
    ref_start: int = 0
    ref_end: Optional[int] = None
    ref_step: int = 1

    def __post_init__(self) -> None:
        if self.n_frames < 1:
            raise ValueError(tr('平均する画像数は1以上にしてください（現在: {n_frames}）。').format(n_frames=self.n_frames))
        if self.start_offset < 0:
            raise ValueError(tr('平均の開始位置は0以上にしてください（現在: {start_offset}）。').format(start_offset=self.start_offset))
        if self.use_range:
            if self.ref_start < 0:
                raise ValueError(tr('参照範囲の開始位置は0以上にしてください（現在: {ref_start}）。').format(ref_start=self.ref_start))
            if self.ref_step < 1:
                raise ValueError(tr('参照範囲の画像間隔は1以上にしてください（現在: {ref_step}）。').format(ref_step=self.ref_step))
            if self.ref_end is not None and self.ref_end <= self.ref_start:
                raise ValueError(
                    tr('参照範囲の終了位置（{ref_end}）は開始位置（{ref_start}）より後にしてください。').format(ref_end=self.ref_end, ref_start=self.ref_start)
                )

    def to_dict(self) -> dict:
        """Return the configuration as serializable values."""
        return {
            "enabled": bool(self.enabled),
            "n_frames": int(self.n_frames),
            "start_offset": int(self.start_offset),
            "use_range": bool(self.use_range),
            "source_path": (str(self.source_path) if self.source_path else None),
            "ref_start": int(self.ref_start),
            "ref_end": (int(self.ref_end) if self.ref_end is not None else None),
            "ref_step": int(self.ref_step),
        }

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "ReferenceFrameConfig":
        """Load configuration values, using defaults for missing fields."""
        if not d:
            return cls()
        ref_end = d.get("ref_end", None)
        if ref_end is not None:
            ref_end = int(ref_end)
            if ref_end < 0:           # Normalize a "through the end" sentinel like -1 to None
                ref_end = None
        return cls(
            enabled=bool(d.get("enabled", False)),
            n_frames=int(d.get("n_frames", 10)),
            start_offset=int(d.get("start_offset", 0)),
            use_range=bool(d.get("use_range", False)),
            source_path=(d.get("source_path") or None),
            ref_start=int(d.get("ref_start", 0)),
            ref_end=ref_end,
            ref_step=int(d.get("ref_step", 1)),
        )


# ============================================================
# Averaging
# ============================================================

def build_averaged_reference(
    loader: ImageLoader,
    n_frames: int,
    start_offset: int = 0,
    *,
    input_mode: str = "legacy_uint8",
) -> np.ndarray:
    """Average selected loader frames and return a float32 reference image.

    Parameters
    ----------
    loader : ImageLoader
        Frame source. Frames are read by index in the selected input mode.
    n_frames : int
        Number of frames to average (>= 1).
    start_offset : int
        Zero-based index of the first frame in the loader's selected range.

    Returns
    -------
    np.ndarray
        Averaged reference frame. dtype=float32, same shape as the input
        frames: height and width, plus a channel axis for color images.

    Notes
    -----
    Frames are accumulated in float64, then divided by the number read and
    converted to float32. This retains fractional intensities without rounding
    to an integer image. For a video, whose frame count is an estimate from
    the container metadata, reading that stops early averages the frames read
    and logs a warning. For inputs with an exact count (image folders and
    multi-page TIFF), a frame that cannot be read raises RuntimeError.
    Reading no frames also raises RuntimeError.
    """
    if n_frames < 1:
        raise ValueError(tr('平均する画像数は1以上にしてください（現在: {n_frames}）。').format(n_frames=n_frames))
    if start_offset < 0:
        raise ValueError(tr('平均の開始位置は0以上にしてください（現在: {start_offset}）。').format(start_offset=start_offset))

    total = loader.total_frames()
    if start_offset + n_frames > total:
        raise ValueError(
            tr('平均する範囲（開始位置 {start_offset}、{n_frames} 枚）が入力画像数（{total} 枚）を超えています。\n開始位置または枚数を減らしてください。').format(start_offset=start_offset, n_frames=n_frames, total=total)
        )

    # Index-based access reads the requested frames without consuming the
    # iterator used for analysis.
    accumulator: Optional[np.ndarray] = None
    count = 0
    for i in range(n_frames):
        idx = start_offset + i
        frame = read_analysis_frame(loader, idx, input_mode)
        if frame is None:
            if bool(getattr(loader, "frame_count_is_exact", False)):
                raise RuntimeError(tr("参照画像を読み込めません。入力画像を確認してから再実行してください。"))
            break
        if accumulator is None:
            accumulator = np.zeros(frame.shape, dtype=np.float64)
        elif accumulator.shape != frame.shape:
            raise RuntimeError(
                tr('画像 {idx} の配列形状 {shape} が、先に読み込んだ画像 {shape2} と異なります。\n画像の大きさと色チャンネル数をそろえてください。').format(idx=idx, shape=frame.shape, shape2=accumulator.shape)
            )
        accumulator += frame.astype(np.float64, copy=False)
        count += 1

    if accumulator is None or count == 0:
        raise RuntimeError(tr("参照フレーム平均化: フレームを1枚も読めませんでした"))
    if count < n_frames:
        logger.warning(
            "参照フレーム平均化: 要求 %d 枚に対し %d 枚しか集められませんでした",
            n_frames, count,
        )

    avg = (accumulator / float(count)).astype(np.float32)
    logger.info(
        "参照フレーム平均化: 枚数=%d, shape=%s, 静止試料・独立で同程度のノイズを仮定した信号対雑音比の理論倍率 √%d ≈ %.2f 倍（実測値ではない）",
        count, avg.shape, count, float(np.sqrt(count)),
    )
    return avg


def build_reference_from_config(
    analysis_loader: Optional[ImageLoader],
    config: Optional[ReferenceFrameConfig],
    *,
    input_mode: str = "legacy_uint8",
) -> Optional[np.ndarray]:
    """Generate a custom reference frame according to a ReferenceFrameConfig.

    Parameters
    ----------
    analysis_loader : Optional[ImageLoader]
        The analysis frame source. Range mode uses this loader's source path
        when ``config.source_path`` is unset. The loader may be None when
        range mode specifies a separate reference source.
    config : Optional[ReferenceFrameConfig]
        Reference configuration. Returns None when None or when
        ``enabled=False``, and the caller should then use "the first
        frame of the analysis loader" as the reference.

    Returns
    -------
    Optional[np.ndarray]
        The reference frame as float32. None when no custom reference is
        used.

    Notes
    -----
    Range mode reads ``[ref_start:ref_end:ref_step]`` from the selected source;
    these indices are independent of the analysis loader's range. Count mode
    reads ``n_frames`` from ``start_offset`` in the analysis loader. Both modes
    use :func:`build_averaged_reference`.

    The reference and analysis frames must have the same height and width.
    Callers validate these dimensions before correlation; this function only
    checks dimensions among the frames used to build the reference.
    """
    clear_reference = getattr(analysis_loader, "clear_reference_nonfinite", None)
    if callable(clear_reference):
        clear_reference()
    if config is None or not config.enabled:
        return None

    if not config.use_range:
        if analysis_loader is None:
            raise ValueError(tr("先に入力データを読み込んでください。"))
        # Count mode uses indices within the analysis loader's selected range.
        reference = build_averaged_reference(
            analysis_loader,
            n_frames=config.n_frames,
            start_offset=config.start_offset,
            input_mode=input_mode,
        )
        retain = getattr(analysis_loader, "retain_reference_nonfinite", None)
        if input_mode == "native" and callable(retain):
            retain(analysis_loader, range(config.start_offset,
                                          config.start_offset + config.n_frames))
        return reference

    # range mode: arbitrary source + explicit range
    if config.source_path:
        source = config.source_path
    elif analysis_loader is not None:
        source = str(analysis_loader.source_path)
    else:
        raise ValueError(tr("先に入力データを読み込んでください。"))
    same_source_as_analysis = bool(
        analysis_loader is not None
        and Path(source).resolve(strict=False)
        == Path(analysis_loader.source_path).resolve(strict=False)
    )
    ref_loader = ImageLoader(
        source,
        start=config.ref_start,
        end=config.ref_end,
        step=config.ref_step,
        # Match the analysis file order for the same source. Separate folders
        # use natural filename order (for example, frame2 before frame10).
        folder_order=(analysis_loader.folder_order
                      if same_source_as_analysis else "natural"),
    )
    try:
        # Reference and target frames must use one high-bit-depth intensity
        # mapping even when they come from different loader instances or the
        # reference range starts at another frame.
        if analysis_loader is not None:
            ref_loader.inherit_high_bit_display_range(analysis_loader)
            set_region = getattr(ref_loader, "set_analysis_intensity_region", None)
            if callable(set_region):
                set_region(getattr(analysis_loader, "analysis_intensity_region", None))
        k = ref_loader.total_frames()
        if k < 1:
            raise ValueError(
                tr('指定した参照範囲に画像がありません（開始 {ref_start}、終了 {ref_end}、間隔 {ref_step}）。\n参照元と範囲を確認してください: {source}').format(source=source, ref_start=config.ref_start, ref_end=config.ref_end, ref_step=config.ref_step)
            )
        ref = build_averaged_reference(
            ref_loader, n_frames=k, start_offset=0, input_mode=input_mode,
        )
        retain = getattr(analysis_loader, "retain_reference_nonfinite", None)
        if input_mode == "native" and callable(retain):
            retain(ref_loader, range(k))
        logger.info(
            "range モード参照: source=%s, 範囲[%s:%s:%s] → %d 枚を平均",
            source, config.ref_start, config.ref_end, config.ref_step, k,
        )
        return ref
    finally:
        ref_loader.close()
