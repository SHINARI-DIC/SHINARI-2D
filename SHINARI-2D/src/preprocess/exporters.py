"""Write grayscale image stacks as TIFF files or 8-bit AVI videos.

The writer classes accept one frame at a time, as a multi-page TIFF, a TIFF
folder, or an AVI. TIFF pixels are float32, or 16-bit integers after
``set_integer_output`` (see ``src.preprocess.integer_output``). The writers
write directly to the supplied paths and may overwrite existing files; callers
manage temporary outputs and cleanup after failure or cancellation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Tuple, Union

import cv2
import numpy as np

try:
    import tifffile  # type: ignore
except ImportError:  # pragma: no cover
    tifffile = None  # type: ignore

from src.preprocess.integer_output import encode_uint16
from src.preprocess.steps import apply_bc_to_uint8
from src.preprocess.steps.base import FixedUint16RangeError

if TYPE_CHECKING:  # pragma: no cover
    from src.preprocess.integer_output import IntegerOutputPlan
    from src.preprocess.steps.fixed_uint16_encoding import FixedUint16OutputPlan

logger = logging.getLogger(__name__)

# 16-bit integer pages: Deflate (zlib level 1), which tifffile writes without
# imagecodecs. No horizontal-differencing predictor: some readers (ImageJ
# 1.53e) ignore it and show the differences instead of the stored values.
_UINT16_TIFF_OPTIONS = {
    "compression": "zlib",
    "compressionargs": {"level": 1},
}


def _display_range_description(
    display_range: Optional[Tuple[float, float]],
    integer_plan: Optional["IntegerOutputPlan"] = None,
) -> Optional[str]:
    """Encode the display intensity limits as TIFF ImageDescription JSON.

    ImageLoader reads these limits for conversion to uint8. Callers pass the
    limits in the processed image's units. With ``integer_plan``, the limits
    are multiplied by its scale to match the stored integers, and
    ``shinari_value_scale`` and ``shinari_background_sha256`` are added. This
    helper only creates metadata; it does not rescale pixel values.
    """
    fields = {}
    if display_range is not None:
        lo, hi = float(display_range[0]), float(display_range[1])
        if hi > lo:
            if integer_plan is not None:
                lo *= integer_plan.scale
                hi *= integer_plan.scale
            fields["shinari_display_min"] = lo
            fields["shinari_display_max"] = hi
    if integer_plan is not None:
        fields["shinari_value_scale"] = int(integer_plan.scale)
        fields["shinari_background_sha256"] = str(integer_plan.background_sha256)
    if not fields:
        return None
    return json.dumps(fields)


class _IntegerOutputCounts:
    """16-bit integer conversion state shared by the TIFF writers."""

    def _init_integer_output(self) -> None:
        self._integer_plan: Optional["IntegerOutputPlan"] = None
        self._fixed_plan: Optional["FixedUint16OutputPlan"] = None
        self.clipped_pixels = 0
        self.clipped_frames = 0
        self.fixed_min_code: Optional[int] = None
        self.fixed_max_code: Optional[int] = None
        self.fixed_s_min: Optional[float] = None
        self.fixed_s_max: Optional[float] = None
        self.fixed_total_spike_pixels: int = 0
        self.fixed_spike_assessed_frames: int = 0
        self.fixed_flat_array_sha256: Optional[str] = None
        self.fixed_background_list_sha256: Optional[str] = None
        self.fixed_expected_frames: list[Tuple[str, Tuple[int, ...], Optional[str]]] = []

    def set_integer_output(self, plan: Optional["IntegerOutputPlan"]) -> None:
        """Store later frames as 16-bit integers; call before the first frame.

        ``clipped_pixels`` and ``clipped_frames`` then count the pixels limited
        to 65535 and the frames that had any. None keeps float32 output.
        """
        if self._frames_written:
            raise RuntimeError("set_integer_output must be called before the first frame.")
        if plan is not None and self._fixed_plan is not None:
            raise RuntimeError("Cannot enable both integer_output and fixed_uint16_output.")
        self._integer_plan = plan

    def set_fixed_uint16_output(self, plan: Optional["FixedUint16OutputPlan"]) -> None:
        """Store later frames using fixed affine uint16 quantization; call before the first frame."""
        if self._frames_written:
            raise RuntimeError("set_fixed_uint16_output must be called before the first frame.")
        if plan is not None and self._integer_plan is not None:
            raise RuntimeError("Cannot enable both integer_output and fixed_uint16_output.")
        self._fixed_plan = plan

    @property
    def integer_output(self) -> Optional["IntegerOutputPlan"]:
        return self._integer_plan

    @property
    def fixed_uint16_output(self) -> Optional["FixedUint16OutputPlan"]:
        return self._fixed_plan

    @property
    def frames_written(self) -> int:
        return self._frames_written

    def _encode(self, frame: np.ndarray) -> np.ndarray:
        assert self._integer_plan is not None
        stored, clipped = encode_uint16(frame, self._integer_plan)
        if clipped:
            self.clipped_pixels += clipped
            self.clipped_frames += 1
        return stored

    def _encode_fixed(self, frame: np.ndarray, idx: int) -> np.ndarray:
        assert self._fixed_plan is not None
        plan = self._fixed_plan
        values = np.asarray(frame)
        if values.ndim != 2:
            raise ValueError(f"Expected a 2D frame; got shape {values.shape}")
        if not np.all(np.isfinite(values)):
            raise FixedUint16RangeError(
                "Fixed uint16 export encountered non-finite values.",
                reason="nonfinite",
                frame_index=int(idx),
            )
        if plan.already_encoded_in_pipeline:
            q = np.rint(values.astype(np.float32, copy=False))
        else:
            q = np.rint(np.float32(plan.offset) + np.float32(plan.scale) * values.astype(np.float32, copy=False))
        lo, hi = float(np.min(q)), float(np.max(q))
        if plan.fail_on_clip and (lo < 0.0 or hi > 65535.0):
            raise FixedUint16RangeError(
                f"Fixed uint16 export out of range [0, 65535] at frame {idx}: [{lo:g}, {hi:g}]",
                reason="out_of_range",
                q_min=lo,
                q_max=hi,
                frame_index=int(idx),
            )
        return np.clip(q, 0.0, 65535.0).astype(np.uint16)

    def _record_fixed_stats(self, codes: np.ndarray, frame_ctx: Optional[Mapping[str, Any]]) -> None:
        cmin = int(np.min(codes))
        cmax = int(np.max(codes))
        self.fixed_min_code = cmin if self.fixed_min_code is None else min(self.fixed_min_code, cmin)
        self.fixed_max_code = cmax if self.fixed_max_code is None else max(self.fixed_max_code, cmax)
        if frame_ctx:
            if frame_ctx.get("s_min") is not None:
                sv = float(frame_ctx["s_min"])
                self.fixed_s_min = sv if self.fixed_s_min is None else min(self.fixed_s_min, sv)
            if frame_ctx.get("s_max") is not None:
                sv = float(frame_ctx["s_max"])
                self.fixed_s_max = sv if self.fixed_s_max is None else max(self.fixed_s_max, sv)
            spk = frame_ctx.get("center_bright_spike_pixels")
            if spk is not None:
                self.fixed_total_spike_pixels += int(spk)
                self.fixed_spike_assessed_frames += 1
            if self.fixed_flat_array_sha256 is None and frame_ctx.get("flat_array_sha256"):
                self.fixed_flat_array_sha256 = str(frame_ctx["flat_array_sha256"])
            if self.fixed_background_list_sha256 is None and frame_ctx.get("background_list_sha256"):
                self.fixed_background_list_sha256 = str(frame_ctx["background_list_sha256"])

    def fixed_manifest_summary(self) -> Dict[str, Any]:
        """Return aggregated metrics for ``.shinari_preprocess_manifest.json``."""
        plan = self._fixed_plan
        return {
            "recipe_id": plan.recipe_id if plan is not None else "",
            "offset": float(plan.offset) if plan is not None else None,
            "scale": float(plan.scale) if plan is not None else None,
            "compression_mode": plan.compression_mode if plan is not None else "",
            "n_frames_written": int(self._frames_written),
            "min_code": self.fixed_min_code,
            "max_code": self.fixed_max_code,
            "s_min": self.fixed_s_min,
            "s_max": self.fixed_s_max,
            "total_spike_pixels": int(self.fixed_total_spike_pixels),
            "spike_assessed_frames": int(self.fixed_spike_assessed_frames),
            "flat_array_sha256": self.fixed_flat_array_sha256,
            "background_list_sha256": self.fixed_background_list_sha256,
        }


def _fixed_tiff_write_kwargs(plan: "FixedUint16OutputPlan") -> Dict[str, Any]:
    kw: Dict[str, Any] = {"rowsperstrip": int(plan.rows_per_strip)}
    if plan.compression_mode == "deflate_pred2":
        kw["compression"] = "deflate"
        kw["compressionargs"] = {"level": int(plan.deflate_level)}
        kw["predictor"] = 2
    elif plan.compression_mode == "deflate":
        kw["compression"] = "deflate"
        kw["compressionargs"] = {"level": int(plan.deflate_level)}
        kw["predictor"] = 1
    else:  # "none"
        kw["compression"] = None
    return kw


def _extract_source_tiff_number(source_name: Optional[str], idx: int) -> int:
    if source_name:
        matches = re.findall(r"(\d+)", Path(source_name).stem)
        if matches:
            return int(matches[-1])
    return int(idx) + 1


def _fixed_frame_description(
    idx: int,
    plan: "FixedUint16OutputPlan",
    display_range: Optional[Tuple[float, float]],
    frame_ctx: Optional[Mapping[str, Any]],
    resolved_source_name: str,
) -> Optional[str]:
    if not plan.embed_provenance_description:
        return None
    ctx = frame_ctx or {}
    off_txt = int(plan.offset) if float(plan.offset).is_integer() else float(plan.offset)
    sc_txt = int(plan.scale) if float(plan.scale).is_integer() else float(plan.scale)
    fields: Dict[str, Any] = {
        "method": str(plan.recipe_id),
        "formula": f"S=(code-{off_txt})/{sc_txt} OD",
        "source_TIFF": _extract_source_tiff_number(resolved_source_name, idx),
        "source_name": resolved_source_name,
        "phase": int(ctx.get("output_phase_1based", idx + 1)),
    }
    for key in (
        "temporal_first",
        "temporal_last",
        "raw_input_first",
        "raw_input_last",
        "center_bright_spike_pixels",
        "flat_array_sha256",
        "background_list_sha256",
    ):
        if key in ctx:
            fields[key] = ctx[key]
    if display_range is not None:
        lo, hi = float(display_range[0]), float(display_range[1])
        if hi > lo:
            if not plan.bc_after_encoding:
                lo = float(plan.offset) + float(plan.scale) * lo
                hi = float(plan.offset) + float(plan.scale) * hi
            fields["shinari_display_min"] = lo
            fields["shinari_display_max"] = hi
    return json.dumps(fields, ensure_ascii=False)


def _verify_written_fixed_page(
    page: Any,
    expected_codes: Optional[np.ndarray],
    plan: "FixedUint16OutputPlan",
    expected_description: Optional[str],
    *,
    expected_sha256: Optional[str] = None,
    expected_shape: Optional[Tuple[int, ...]] = None,
) -> None:
    if int(page.bitspersample) != 16 or np.dtype(page.dtype) != np.uint16:
        raise IOError(
            f"Fixed uint16 TIFF verification failed: bitspersample={page.bitspersample}, dtype={page.dtype}"
        )
    if plan.compression_mode == "deflate_pred2":
        expected_comp = (8, 32946)
        expected_pred = 2
    elif plan.compression_mode == "deflate":
        expected_comp = (8, 32946)
        expected_pred = 1
    else:
        expected_comp = (1,)
        expected_pred = 1
    if int(page.compression) not in expected_comp or int(getattr(page, "predictor", 1)) != expected_pred:
        raise IOError(
            f"Fixed uint16 TIFF header mismatch: compression={page.compression}, predictor={getattr(page, 'predictor', None)}"
        )
    if expected_description is not None:
        actual_desc = json.loads(page.description or "")
        if actual_desc != json.loads(expected_description):
            raise IOError("Fixed uint16 TIFF ImageDescription verification mismatch.")
    actual_arr = page.asarray()
    if expected_codes is not None:
        if not np.array_equal(actual_arr, expected_codes):
            raise IOError("Fixed uint16 TIFF pixel readback verification mismatch.")
    elif expected_sha256 is not None:
        if expected_shape is not None and tuple(actual_arr.shape) != tuple(expected_shape):
            raise IOError(
                f"Fixed uint16 TIFF shape mismatch: {actual_arr.shape} vs {expected_shape}"
            )
        actual_sha = hashlib.sha256(np.ascontiguousarray(actual_arr).tobytes(order="C")).hexdigest()
        if actual_sha != expected_sha256:
            raise IOError("Fixed uint16 TIFF pixel SHA-256 readback verification mismatch.")


# ============================================================
# Streaming export
# ============================================================

class TiffStackWriter(_IntegerOutputCounts):
    """A streaming multi-page TIFF writer.

    Inside a ``with`` block, ``write_frame(idx, frame)`` appends a 2D frame,
    cast to float32 (uncompressed, contiguous pages). After
    ``set_integer_output`` the frame is stored as compressed uint16 pages
    that tifffile reads as one series. Frames are stored in call order;
    ``idx`` is ignored. The writer does not retain the complete image stack
    in memory.
    """

    def __init__(self, path: Union[str, Path], bigtiff: bool = True) -> None:
        if tifffile is None:
            raise ImportError("tifffile is required to write 32-bit TIFF.")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer: Optional["tifffile.TiffWriter"] = tifffile.TiffWriter(
            str(self.path), bigtiff=bigtiff
        )
        self._frames_written = 0
        # Store display intensity limits on the first page for ImageLoader.
        self._display_range: Optional[Tuple[float, float]] = None
        self._init_integer_output()

    def set_display_range(self, bc_min: float, bc_max: float) -> None:
        """Call before writing the first frame to embed the display range into the
        metadata."""
        self._display_range = (float(bc_min), float(bc_max))

    def write_frame(
        self,
        idx: int,
        frame: np.ndarray,
        frame_ctx: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if self._writer is None:
            raise RuntimeError("TiffStackWriter is closed.")
        if self._fixed_plan is not None:
            self._write_fixed_uint16(idx, frame, frame_ctx)
            return
        if self._integer_plan is not None:
            self._write_uint16(frame)
            return
        f = np.asarray(frame)
        if f.dtype != np.float32:
            f = f.astype(np.float32, copy=False)
        if f.ndim != 2:
            raise ValueError(
                f"TiffStackWriter.write_frame expects 2D; got shape {f.shape}"
            )
        # Attach the display-range description only to the first page.
        kw = {}
        if self._frames_written == 0:
            desc = _display_range_description(self._display_range)
            if desc is not None:
                kw["description"] = desc
        self._writer.write(f, photometric="minisblack", contiguous=True, **kw)
        self._frames_written += 1

    def _write_fixed_uint16(
        self,
        idx: int,
        frame: np.ndarray,
        frame_ctx: Optional[Mapping[str, Any]],
    ) -> None:
        assert self._fixed_plan is not None
        plan = self._fixed_plan
        codes = self._encode_fixed(frame, idx)
        self._record_fixed_stats(codes, frame_ctx)
        src_name = str((frame_ctx or {}).get("source_name") or f"frame_{int(idx) + 1:06d}.tif")
        desc = _fixed_frame_description(idx, plan, self._display_range, frame_ctx, src_name)
        kw = _fixed_tiff_write_kwargs(plan)
        if desc is not None:
            kw["description"] = desc
        self._writer.write(codes, photometric="minisblack", metadata=None, **kw)
        pixel_sha = str((frame_ctx or {}).get("pixel_sha256") or "")
        if not pixel_sha:
            pixel_sha = hashlib.sha256(np.ascontiguousarray(codes).tobytes(order="C")).hexdigest()
        self.fixed_expected_frames.append((pixel_sha, tuple(codes.shape), desc))
        self._frames_written += 1

    def _write_uint16(self, frame: np.ndarray) -> None:
        f = np.asarray(frame)
        if f.ndim != 2:
            raise ValueError(
                f"TiffStackWriter.write_frame expects 2D; got shape {f.shape}"
            )
        stored = self._encode(f)
        kw = {}
        if self._frames_written == 0:
            kw["description"] = _display_range_description(
                self._display_range, self._integer_plan
            )
        # Compressed pages cannot be contiguous. Without tifffile's shape
        # metadata, its reader still groups the equal pages into one series.
        self._writer.write(
            stored, photometric="minisblack", metadata=None,
            **_UINT16_TIFF_OPTIONS, **kw,
        )
        self._frames_written += 1

    def close(self, *, verify: bool = True) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
            try:
                if verify and self._fixed_plan is not None and self.fixed_expected_frames:
                    plan = self._fixed_plan
                    with tifffile.TiffFile(str(self.path)) as tif:
                        if len(tif.pages) != len(self.fixed_expected_frames):
                            raise IOError(
                                f"Fixed uint16 stack page count mismatch: {len(tif.pages)} vs {len(self.fixed_expected_frames)}"
                            )
                        for page, (expected_sha, expected_shape, expected_desc) in zip(
                            tif.pages, self.fixed_expected_frames
                        ):
                            _verify_written_fixed_page(
                                page,
                                None,
                                plan,
                                expected_desc,
                                expected_sha256=expected_sha,
                                expected_shape=expected_shape,
                            )
            finally:
                self.fixed_expected_frames.clear()
            logger.info(
                "Closed %s TIFF: %s  (%d frames)",
                "fixed 16-bit OD"
                if self._fixed_plan is not None
                else "16-bit integer"
                if self._integer_plan is not None
                else "32-bit",
                self.path, self._frames_written,
            )

    def __enter__(self) -> "TiffStackWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(verify=(exc_type is None))


class TiffFolderWriter(_IntegerOutputCounts):
    """A streaming TIFF folder writer (1 frame = 1 file).

    Each 2D frame is cast to float32 and saved as an uncompressed TIFF, or,
    after ``set_integer_output``, saved as a compressed 16-bit integer TIFF.
    ``idx`` determines the zero-padded filename (by default ``Img000000.tif``,
    ``Img000001.tif``, ...); writing the same index again replaces that file.
    SHINARI-2D can load these files individually.

    Usage example::

        with TiffFolderWriter("out_dir/") as w:
            pipeline.apply_streaming_with_temporal(
                stack, ctx,
                on_frame=lambda i, frame, c: w.write_frame(i, frame),
            )
    """

    def __init__(
        self,
        out_dir: Union[str, Path],
        prefix: str = "Img",
        digits: int = 6,
        suffix: str = ".tif",
    ) -> None:
        if tifffile is None:
            raise ImportError("tifffile is required to write 32-bit TIFF.")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = str(prefix)
        self.digits = int(digits)
        self.suffix = str(suffix)
        self._frames_written = 0
        self._closed = False
        # Repeat display intensity limits because any file may be the start frame.
        self._display_range: Optional[Tuple[float, float]] = None
        self._init_integer_output()

    def set_display_range(self, bc_min: float, bc_max: float) -> None:
        self._display_range = (float(bc_min), float(bc_max))

    def _filename_for(self, idx: int, frame_ctx: Optional[Mapping[str, Any]] = None) -> Path:
        if self._fixed_plan is not None:
            if self._fixed_plan.preserve_source_filenames and frame_ctx and frame_ctx.get("source_name"):
                src = Path(str(frame_ctx["source_name"])).name
                if src.lower().endswith((".tif", ".tiff")):
                    return self.out_dir / src
                return self.out_dir / f"{Path(src).stem}{self.suffix}"
            return self.out_dir / f"frame_{int(idx) + 1:06d}{self.suffix}"
        return self.out_dir / f"{self.prefix}{int(idx):0{self.digits}d}{self.suffix}"

    def write_frame(
        self,
        idx: int,
        frame: np.ndarray,
        frame_ctx: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("TiffFolderWriter is closed.")
        if self._fixed_plan is not None:
            self._write_fixed_uint16(idx, frame, frame_ctx)
            return
        if self._integer_plan is not None:
            self._write_uint16(idx, frame)
            return
        f = np.asarray(frame)
        if f.dtype != np.float32:
            f = f.astype(np.float32, copy=False)
        if f.ndim != 2:
            raise ValueError(
                f"TiffFolderWriter.write_frame expects 2D; got shape {f.shape}"
            )
        out_path = self._filename_for(idx)
        # Store uncompressed pixels and the optional display-range metadata.
        kw = {}
        desc = _display_range_description(self._display_range)
        if desc is not None:
            kw["description"] = desc
        tifffile.imwrite(str(out_path), f, photometric="minisblack", **kw)
        self._frames_written += 1

    def _write_fixed_uint16(
        self,
        idx: int,
        frame: np.ndarray,
        frame_ctx: Optional[Mapping[str, Any]],
    ) -> None:
        assert self._fixed_plan is not None
        plan = self._fixed_plan
        codes = self._encode_fixed(frame, idx)
        self._record_fixed_stats(codes, frame_ctx)
        out_path = self._filename_for(idx, frame_ctx)
        src_name = str((frame_ctx or {}).get("source_name") or out_path.name)
        desc = _fixed_frame_description(idx, plan, self._display_range, frame_ctx, src_name)
        kw = _fixed_tiff_write_kwargs(plan)
        if desc is not None:
            kw["description"] = desc
        tmp_path = out_path.with_name(f".p-{uuid.uuid4().hex[:8]}.tmp")
        try:
            tifffile.imwrite(str(tmp_path), codes, photometric="minisblack", metadata=None, **kw)
            with tifffile.TiffFile(str(tmp_path)) as tif:
                if len(tif.pages) != 1:
                    raise IOError(f"Expected 1 page in {out_path.name}; found {len(tif.pages)}")
                _verify_written_fixed_page(tif.pages[0], codes, plan, desc)
            os.replace(tmp_path, out_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self._frames_written += 1

    def _write_uint16(self, idx: int, frame: np.ndarray) -> None:
        f = np.asarray(frame)
        if f.ndim != 2:
            raise ValueError(
                f"TiffFolderWriter.write_frame expects 2D; got shape {f.shape}"
            )
        stored = self._encode(f)
        # Every file carries the scale and background digest. metadata=None
        # leaves out tifffile's second ImageDescription, which libtiff
        # reports as unsorted tags when OpenCV reads the file.
        tifffile.imwrite(
            str(self._filename_for(idx)), stored, photometric="minisblack",
            metadata=None,
            description=_display_range_description(self._display_range, self._integer_plan),
            **_UINT16_TIFF_OPTIONS,
        )
        self._frames_written += 1

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            logger.info(
                "Closed TIFF folder: %s  (%d frames)",
                self.out_dir, self._frames_written,
            )

    def __enter__(self) -> "TiffFolderWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class AviStackWriter:
    """A streaming 8-bit AVI writer.

    ``bc_min`` and ``bc_max`` are the lower and upper display intensity limits.
    Every ``write_frame`` call maps the input through those limits to
    uint8, including uint8 inputs. The default MJPG codec uses lossy compression.
    OpenCV's VideoWriter opens on the first 2D frame; later frames must have the
    same dimensions. Frames are appended in call order; ``idx`` is ignored.
    Writing after ``close`` raises ``RuntimeError``, as in the other writers.
    """

    def __init__(
        self,
        path: Union[str, Path],
        fps: float,
        bc_min: float,
        bc_max: float,
        codec: str = "MJPG",
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.bc_min = float(bc_min)
        self.bc_max = float(bc_max)
        self.codec = codec
        self._writer: Optional[cv2.VideoWriter] = None
        self._is_color = False
        self._frames_written = 0
        self._closed = False

    def _ensure_writer(self, h: int, w: int) -> None:
        if self._writer is not None:
            return
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        gray = cv2.VideoWriter(str(self.path), fourcc, self.fps, (w, h), isColor=False)
        if gray.isOpened():
            self._writer = gray
            return
        gray.release()
        color = cv2.VideoWriter(str(self.path), fourcc, self.fps, (w, h), isColor=True)
        if color.isOpened():
            self._writer = color
            self._is_color = True
            return
        raise RuntimeError(f"Cannot open VideoWriter: {self.path}")

    def write_frame(self, idx: int, frame_float: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("AviStackWriter is closed.")
        u8 = apply_bc_to_uint8(frame_float, self.bc_min, self.bc_max)
        if u8.ndim != 2:
            raise ValueError(
                f"AviStackWriter.write_frame expects 2D; got shape {u8.shape}"
            )
        h, w = u8.shape
        self._ensure_writer(h, w)
        if self._is_color:
            self._writer.write(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR))  # type: ignore[union-attr]
        else:
            self._writer.write(u8)  # type: ignore[union-attr]
        self._frames_written += 1

    def close(self) -> None:
        self._closed = True
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            logger.info(
                "Closed AVI: %s  (%d frames @ %.1f fps)",
                self.path, self._frames_written, self.fps,
            )

    def __enter__(self) -> "AviStackWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
