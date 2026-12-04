"""Check that a re-selected input is the source of restored project results.

A project stores the path of its input, not the images.  When that input has
been moved, the user can point at its new location. This module compares
the selection with what the project recorded, from the cheapest property to
the most expensive one:

1. kind: an image folder, a video file, or a multi-page TIFF;
2. frame count within the saved analysis range;
3. image size;
4. pixel type (a raw 12-bit folder and its processed float32 copy have the
   same names, count and size);
5. content: the analysis reference image is rebuilt from the selection in
   the way the analysis built it and compared with the stored one. Differences
   in at most 1% of reference pixels may be accepted if the rebuilt display
   image exactly matches the stored display image. A folder of packed TIFF
   with 10, 12 or 14 bits per sample whose stored original-value reference
   holds OpenCV's values, 2 ** (16 - bits) times the stored ones, as versions
   up to 1.26.3 read them, is accepted at exactly that factor. OpenCV cannot
   decode 9, 11, 13 or 15 bits, so no reference of those folders holds a
   factor.

The reference comparison does not establish that every frame is identical.

A similarity score is never used to accept an input: neighbouring frames of
one recording score almost as high as the right frame.  When the stored
reference cannot be rebuilt from the selection alone (image processing or
ghost removal before the analysis, a reference taken from another input, or
no stored reference) the check reports ``unverified`` and the caller asks
the user.  This module does not depend on Qt.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from src.core.io_handler import (
    ANALYSIS_INPUT_LEGACY_UINT8,
    ANALYSIS_INPUT_NATIVE,
    HIGH_BIT_DTYPE_NAMES,
    ImageLoader,
    loader_display_image,
    read_analysis_frame,
)
from src.core.reference_builder import (
    ReferenceFrameConfig,
    build_reference_from_config,
)
from src.i18n import tr

logger = logging.getLogger(__name__)

MATCH = "match"
UNVERIFIED = "unverified"
MISMATCH = "mismatch"

REASON_MODE = "mode"
REASON_COUNT = "count"
REASON_SIZE = "size"
REASON_DTYPE = "dtype"
REASON_CONTENT = "content"
REASON_UNREADABLE = "unreadable"

# Reasons for an ``unverified`` result.
UNVERIFIED_PREPROCESSED = "preprocessed"
UNVERIFIED_SEPARATE_REFERENCE = "separate_reference"
UNVERIFIED_LONG_REFERENCE = "long_reference"
UNVERIFIED_NO_REFERENCE = "no_reference"

# Rebuilding an averaged reference reads every frame it averages.  Beyond
# this many frames the check would cost about as much as reading the input,
# so the content is left to the user's confirmation instead.
MAX_REFERENCE_REBUILD_FRAMES = 100

_FILE_MODES = ("video", "multipage_tif")


@dataclass(frozen=True)
class SourceExpectation:
    """What the restored results require of their input."""

    source_mode: str            # "folder" | "video" | "multipage_tif" | ""
    folder_order: str           # "natural" | "lexical"
    frame_start: int
    frame_end: Optional[int]    # exclusive; None = through the end
    frame_step: int
    needed_frames: int          # selected frames the results refer to
    image_shape: Optional[Tuple[int, int]]
    source_dtype: Optional[str]  # recorded decoded pixel type, if any
    high_bit_source: bool       # an 8-bit conversion was recorded
    analysis_input_mode: str    # "native" | "legacy_uint8"
    reference: Optional[np.ndarray] = field(default=None, compare=False, repr=False)
    reference_display: Optional[np.ndarray] = field(
        default=None, compare=False, repr=False)
    reference_config: ReferenceFrameConfig = field(
        default_factory=ReferenceFrameConfig)
    uncheckable_reason: str = ""  # "" when the content can be compared

    @property
    def source_kind(self) -> str:
        """``"folder"`` or ``"file"`` -- what the user has to select."""
        return "file" if self.source_mode in _FILE_MODES else "folder"


@dataclass(frozen=True)
class RelinkCheck:
    """Outcome of :func:`verify_relinked_source`."""

    status: str                 # MATCH | UNVERIFIED | MISMATCH
    reason: str = ""
    detail: Mapping[str, Any] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.status == MATCH


def source_mode_for_path(path: str) -> str:
    """Infer a loader mode from a recorded path whose mode was not saved."""
    suffix = Path(str(path or "")).suffix.lower()
    if suffix in ImageLoader._VIDEO_EXTENSIONS:
        return "video"
    if suffix in ImageLoader._IMAGE_EXTENSIONS:
        return "multipage_tif"
    return "folder"


def reference_config_from_preset(preset: Mapping[str, Any]) -> ReferenceFrameConfig:
    """Rebuild the custom-reference settings the way the GUI restores them."""
    data = dict(preset or {})
    if "ref_custom_enabled" in data:
        if not bool(data.get("ref_custom_enabled", False)):
            return ReferenceFrameConfig(enabled=False)
        mode = str(data.get("ref_source_mode", "same") or "same")
        source = str(data.get("ref_source_path", "") or "")
        end = int(data.get("ref_end", -1))
        return ReferenceFrameConfig(
            enabled=True,
            use_range=True,
            source_path=(source if mode in ("file", "folder") and source else None),
            ref_start=int(data.get("ref_start", 0)),
            ref_end=None if end < 0 else end,
            ref_step=max(1, int(data.get("ref_step", 1))),
        )
    if bool(data.get("ref_avg_enabled", False)):
        # The older offset-averaging format, migrated as _apply_preset does.
        count = int(data.get("ref_avg_n_frames", 10))
        offset = int(data.get("ref_avg_start_offset", 0))
        start = int(data.get("frame_start", 0))
        step = max(int(data.get("frame_step", 1)), 1)
        return ReferenceFrameConfig(
            enabled=True,
            use_range=True,
            ref_start=start + offset * step,
            ref_end=start + (offset + count) * step,
            ref_step=step,
        )
    return ReferenceFrameConfig(enabled=False)


def expectation_from_state(
    *,
    preset: Mapping[str, Any],
    source_path: str,
    source_mode: str,
    folder_order: str,
    result_count: int,
    results_first_rel_idx: int,
    analysis_reference: Optional[np.ndarray],
    analysis_reference_display: Optional[np.ndarray],
) -> SourceExpectation:
    """Describe the input of restored results.

    ``preset`` is the analysis preset stored with the results.
    ``analysis_reference`` is the image the analysis used as its reference
    (original values or the 8-bit image); ``analysis_reference_display`` is
    its 8-bit display copy, stored only next to an original-value reference.
    """
    data = dict(preset or {})
    mode = str(source_mode or "") or source_mode_for_path(source_path)
    end_value = int(data.get("frame_end", -1))
    record = data.get("input_intensity_conversion")
    record = record if isinstance(record, dict) else {}
    recorded_mode = str(record.get("analysis_input_mode", "") or "")
    analysis_mode = (
        recorded_mode
        if recorded_mode in (ANALYSIS_INPUT_NATIVE, ANALYSIS_INPUT_LEGACY_UINT8)
        # Results saved before the original-value analysis used 8-bit images.
        else ANALYSIS_INPUT_LEGACY_UINT8
    )
    dtype = str(record.get("source_dtype", "") or "")
    reference = analysis_reference
    shape = (
        tuple(int(v) for v in np.shape(reference)[:2])
        if reference is not None else None
    )
    config = reference_config_from_preset(data)
    imaging = data.get("imaging")
    if reference is None:
        reason = UNVERIFIED_NO_REFERENCE
    elif ((isinstance(imaging, dict) and bool(imaging.get("enabled", False)))
            or bool(data.get("preprocess_static_layer", False))):
        reason = UNVERIFIED_PREPROCESSED
    elif config.enabled and config.source_path:
        reason = UNVERIFIED_SEPARATE_REFERENCE
    else:
        reason = ""
    return SourceExpectation(
        source_mode=mode,
        folder_order=str(folder_order or "natural"),
        frame_start=max(0, int(data.get("frame_start", 0))),
        frame_end=None if end_value < 0 else end_value,
        frame_step=max(1, int(data.get("frame_step", 1))),
        needed_frames=max(0, int(result_count) + int(results_first_rel_idx)),
        image_shape=shape,
        source_dtype=dtype if dtype and dtype != "unknown" else None,
        # The first conversion record was written only for 16-bit or
        # floating-point input and does not name the pixel type.
        high_bit_source=(
            record.get("schema") == "shinari/intensity-conversion/1"),
        analysis_input_mode=analysis_mode,
        reference=reference,
        reference_display=analysis_reference_display,
        reference_config=config,
        uncheckable_reason=reason,
    )


def open_relink_loader(path, exp: SourceExpectation) -> ImageLoader:
    """Open ``path`` with the analysis range and file order of the results."""
    return ImageLoader(
        str(path),
        start=exp.frame_start,
        end=exp.frame_end,
        step=exp.frame_step,
        folder_order=exp.folder_order,
    )


def _same_pixels(left: Optional[np.ndarray], right: Optional[np.ndarray]) -> bool:
    if left is None or right is None:
        return False
    a = np.asarray(left)
    b = np.asarray(right)
    if a.shape != b.shape:
        return False
    if np.issubdtype(a.dtype, np.floating) and np.issubdtype(b.dtype, np.floating):
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


# A different replacement of NaN or Inf pixels by an older version changes
# only those few pixels; a reprocessed folder changes nearly all of them.
_REPLACED_PIXEL_FRACTION = 0.01


def _differs_only_in_few_pixels(left: Optional[np.ndarray],
                                right: Optional[np.ndarray]) -> bool:
    """Whether two references differ in at most 1 % of their pixels."""
    if left is None or right is None:
        return False
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        return False
    different = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    return int(np.count_nonzero(different)) <= _REPLACED_PIXEL_FRACTION * a.size


def _reference_frame_count(loader: ImageLoader, config: ReferenceFrameConfig) -> int:
    end = config.ref_end
    if end is None:
        end = loader.raw_total_frames()
    return len(range(int(config.ref_start), int(end), max(1, int(config.ref_step))))


def _rebuild_reference(loader: ImageLoader, exp: SourceExpectation) -> Optional[np.ndarray]:
    """Build the reference from ``loader`` as the analysis did."""
    mode = exp.analysis_input_mode
    if exp.reference_config.enabled:
        return build_reference_from_config(
            loader, exp.reference_config, input_mode=mode)
    return read_analysis_frame(loader, 0, mode)


# Bits per sample of the packed TIFF that OpenCV decodes, at 2 ** (16 - bits)
# times the stored values. It cannot decode 9, 11, 13 or 15 bits.
_OPENCV_PACKED_TIFF_BITS = (10, 12, 14)


def _matches_opencv_packed_reference(
    loader: ImageLoader, exp: SourceExpectation, rebuilt: np.ndarray,
) -> bool:
    """Accept a reference saved from OpenCV's values of a packed TIFF folder.

    Up to 1.26.3, an image folder of packed 10, 12 or 14-bit TIFF was decoded
    by OpenCV, which returns each value multiplied by 2 ** (16 - bits) (64, 16
    and 4), and an original-value analysis stored that reference. Folders of
    9, 11, 13 or 15 bits could not be read then, so they get no factor. Only a
    folder the loader reads as packed, and only that exact factor, passes;
    any other uniformly rescaled folder is still a content mismatch.
    """
    if exp.analysis_input_mode != ANALYSIS_INPUT_NATIVE or loader.mode != "folder":
        return False
    packed_bits = getattr(loader, "packed_tiff_bits", None)
    bits = packed_bits() if callable(packed_bits) else None
    if bits not in _OPENCV_PACKED_TIFF_BITS:
        return False
    values = np.asarray(rebuilt)
    if not np.issubdtype(values.dtype, np.floating):
        return False
    # Multiplying by a power of two is exact, so the stored values match
    # bit for bit, as they do for any other accepted reference.
    scaled = values.astype(np.float64) * float(1 << (16 - int(bits)))
    return _same_pixels(scaled, exp.reference)


def _content_matches(loader: ImageLoader, exp: SourceExpectation) -> bool:
    rebuilt = _rebuild_reference(loader, exp)
    if rebuilt is None:
        return False
    if _same_pixels(rebuilt, exp.reference):
        return True
    if _matches_opencv_packed_reference(loader, exp, rebuilt):
        return True
    # An original-value reference is stored with its 8-bit display copy.
    # Accept an identical display image as well, so a difference in how an
    # older version replaced NaN or Inf pixels does not reject the input --
    # but only when the references differ in a few pixels. The display range
    # follows the image, so a uniformly rescaled or offset folder (a * I + b)
    # gives the same display copy and must not pass.
    if (exp.reference_display is not None
            and _differs_only_in_few_pixels(rebuilt, exp.reference)):
        display = loader_display_image(loader, rebuilt, exp.analysis_input_mode)
        if _same_pixels(display, exp.reference_display):
            return True
    return False


def verify_relinked_source(loader: ImageLoader, exp: SourceExpectation) -> RelinkCheck:
    """Compare a selected input with the input the results were made from.

    ``loader`` must be opened with :func:`open_relink_loader`.  Returns
    ``match`` only after the content comparison succeeded, ``unverified``
    when everything that can be compared matched but the content cannot be
    compared, and ``mismatch`` with the first property that differs.
    """
    detail: Dict[str, Any] = {}
    if exp.source_mode and loader.mode != exp.source_mode:
        return RelinkCheck(MISMATCH, REASON_MODE, {
            "expected": exp.source_mode, "found": loader.mode,
        })
    try:
        total = int(loader.total_frames())
        detail["frames"] = total
        detail["needed"] = int(exp.needed_frames)
        if total < exp.needed_frames:
            return RelinkCheck(MISMATCH, REASON_COUNT, detail)
        detail["extra_frames"] = total - int(exp.needed_frames)
        sample = loader.first_frame()
        if sample is None:
            return RelinkCheck(MISMATCH, REASON_UNREADABLE, detail)
        shape = tuple(int(v) for v in sample.shape[:2])
        if exp.image_shape is not None and shape != tuple(exp.image_shape):
            detail.update({"shape": shape, "expected_shape": tuple(exp.image_shape)})
            return RelinkCheck(MISMATCH, REASON_SIZE, detail)
        dtype = loader.source_dtype_name()
        if exp.source_dtype is not None and dtype != exp.source_dtype:
            detail.update({"dtype": dtype, "expected_dtype": exp.source_dtype})
            return RelinkCheck(MISMATCH, REASON_DTYPE, detail)
        if exp.high_bit_source and dtype not in HIGH_BIT_DTYPE_NAMES:
            # The project records a 16-bit or floating-point input.
            detail.update({"dtype": dtype, "expected_dtype": "uint16/float"})
            return RelinkCheck(MISMATCH, REASON_DTYPE, detail)
    except Exception:
        logger.warning("Selected source could not be read for relinking", exc_info=True)
        return RelinkCheck(MISMATCH, REASON_UNREADABLE, detail)

    reason = exp.uncheckable_reason
    if (not reason and exp.reference_config.enabled
            and _reference_frame_count(loader, exp.reference_config)
            > MAX_REFERENCE_REBUILD_FRAMES):
        reason = UNVERIFIED_LONG_REFERENCE
    if reason:
        return RelinkCheck(UNVERIFIED, reason, detail)
    try:
        matches = _content_matches(loader, exp)
    except Exception:
        # A reference range or pixel type the selection cannot provide.
        logger.info("Reference could not be rebuilt from the selection", exc_info=True)
        matches = False
    if not matches:
        return RelinkCheck(MISMATCH, REASON_CONTENT, detail)
    return RelinkCheck(MATCH, "", detail)


def relink_mismatch_message(check: RelinkCheck, exp: SourceExpectation) -> str:
    """Two-line explanation of why a selection was not accepted."""
    detail = dict(check.detail)
    if check.reason == REASON_MODE:
        if exp.source_mode == "video":
            return tr("保存時の入力は動画ファイルです。\n動画ファイルを選んでください。")
        if exp.source_mode == "multipage_tif":
            return tr("保存時の入力は複数ページTIFFです。\nそのTIFFファイルを選んでください。")
        return tr("保存時の入力は画像フォルダです。\nフォルダを選んでください。")
    if check.reason == REASON_COUNT:
        return tr(
            "選んだ入力は {n} フレームで、保存時の {m} フレームより少なくなっています。\n"
            "同じ入力を選んでください。"
        ).format(n=detail.get("frames", 0), m=detail.get("needed", 0))
    if check.reason == REASON_SIZE:
        h, w = detail.get("shape", (0, 0))
        h0, w0 = detail.get("expected_shape", (0, 0))
        return tr(
            "画像の大きさ（{w}×{h}）が保存時（{w0}×{h0}）と違います。\n"
            "同じ入力を選んでください。"
        ).format(w=w, h=h, w0=w0, h0=h0)
    if check.reason == REASON_DTYPE:
        return tr(
            "画像の型（{dtype}）が保存時（{dtype0}）と違います。\n"
            "画像処理の前のフォルダを選んでいないか確かめてください。"
        ).format(dtype=detail.get("dtype"), dtype0=detail.get("expected_dtype"))
    if check.reason == REASON_CONTENT:
        return tr(
            "参照画像の内容が保存時と一致しません。\n"
            "別の撮影や、処理の違う画像を選んでいないか確かめてください。"
        )
    return tr(
        "選んだ入力の画像を読み込めませんでした。\n"
        "場所と画像の形式を確かめてください。"
    )


def relink_unverified_question(check: RelinkCheck) -> str:
    """Two-line question asked when the content cannot be compared."""
    first = {
        UNVERIFIED_PREPROCESSED: tr(
            "画像処理かゴースト除去を使った結果のため、内容は照合できません。"),
        UNVERIFIED_SEPARATE_REFERENCE: tr(
            "参照画像を別の入力から作った結果のため、内容は照合できません。"),
        UNVERIFIED_LONG_REFERENCE: tr(
            "参照画像に使った枚数が多いため、内容は照合していません。"),
    }.get(check.reason, tr("参照画像が保存されていないため、内容は照合できません。"))
    return first + "\n" + tr("フレーム数などは一致しました。この入力を元画像として使いますか？")
