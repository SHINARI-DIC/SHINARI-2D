"""Read frame sequences from grayscale TIFF stacks, image folders, or videos.

ImageStack exposes ``(T, H, W)`` data and returns float32 frames. Storage may be
an array, a TIFF memory map, or an on-demand folder/video/TIFF-page reader. A
TIFF that cannot be mapped (for example a compressed one) is read one page at
a time; a layout that does not allow that falls back to loading the full stack.
``frame_format`` reports each frame's stored pixel type and channel count.
"""

from __future__ import annotations

import io
import logging
import re
import threading
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

try:
    import tifffile  # type: ignore
except ImportError:  # pragma: no cover
    tifffile = None  # type: ignore

logger = logging.getLogger(__name__)


_VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv"}
_TIFF_EXTENSIONS = {".tif", ".tiff"}
_IMAGE_EXTENSIONS = _TIFF_EXTENSIONS | {".png", ".jpg", ".jpeg", ".bmp"}


class ImageDecoderUnavailableError(RuntimeError):
    """A required imagecodecs decoder is missing or unavailable."""


class ImageStack:
    """Frame access over ``(T, H, W)`` arrays or on-demand image readers."""

    def __init__(self, data, source: str = "", lazy: bool = False) -> None:
        # data is either an ndarray or a lazy provider (``_FolderProvider`` etc.)
        # exposing a ``shape`` property + ``__getitem__(int)``.
        if not hasattr(data, "shape"):
            raise ValueError("data must expose a .shape attribute.")
        if len(data.shape) != 3:
            raise ValueError(f"ImageStack expects 3D (T,H,W); got shape {data.shape}")
        self.data = data
        self.source = source
        self.lazy = lazy
        self._closed = False

    # ----------------------------------------------------------
    # Accessors
    # ----------------------------------------------------------

    @property
    def n_frames(self) -> int:
        return int(self.data.shape[0])

    @property
    def height(self) -> int:
        return int(self.data.shape[1])

    @property
    def width(self) -> int:
        return int(self.data.shape[2])

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.data.shape)  # type: ignore[return-value]

    def get_frame(self, idx: int) -> np.ndarray:
        """Return one float32 frame; copy it before modifying its values.

        Existing float32 data may share storage with the result, including a
        read-only TIFF memory map. A separate copy is not guaranteed.
        """
        if self._closed:
            raise ValueError("ImageStack is closed")
        if idx < 0 or idx >= self.n_frames:
            raise IndexError(f"frame index {idx} out of [0, {self.n_frames})")
        frame = np.asarray(self.data[idx])
        if frame.dtype != np.float32:
            frame = frame.astype(np.float32)
        return frame

    def frame_format(self, idx: int) -> Tuple[np.dtype, int]:
        """Return the stored pixel type and channel count of frame ``idx``.

        Both describe the image as decoded, before ``get_frame`` converts it to
        grayscale float32. A colour image in a folder, or a video frame that is
        decoded in colour, reports three or four channels. Folder images may
        differ from frame to frame. Called right after ``get_frame(idx)``, the
        folder and video readers reuse that read.
        """
        if self._closed:
            raise ValueError("ImageStack is closed")
        if idx < 0 or idx >= self.n_frames:
            raise IndexError(f"frame index {idx} out of [0, {self.n_frames})")
        describe = getattr(self.data, "frame_format", None)
        if callable(describe):
            dtype, channels = describe(int(idx))
            return np.dtype(dtype), int(channels)
        # Arrays and TIFF memory maps hold one-channel (T, H, W) frames.
        return np.dtype(self.data.dtype), 1

    def frame_name(self, idx: int) -> Optional[str]:
        """Return the source filename for frame ``idx`` when backed by a folder, else None."""
        if self._closed:
            raise ValueError("ImageStack is closed")
        if idx < 0 or idx >= self.n_frames:
            raise IndexError(f"frame index {idx} out of [0, {self.n_frames})")
        getter = getattr(self.data, "frame_name", None)
        if callable(getter):
            return getter(int(idx))
        return None

    def to_array(self) -> np.ndarray:
        """Return the full stack as a float32 ndarray, possibly sharing storage.

        Providers and dtype conversion allocate a full stack; required memory
        is approximately T * H * W * 4 bytes, excluding reader buffers.
        Use ``iter_frames`` for framewise access.
        As with ``get_frame``, copy the result before modifying its values.
        """
        if self._closed:
            raise ValueError("ImageStack is closed")
        if isinstance(self.data, np.ndarray):
            a = np.asarray(self.data)
            if a.dtype != np.float32:
                a = a.astype(np.float32)
            return a
        # Lazy provider: extract and pack one frame at a time
        out = np.empty(self.shape, dtype=np.float32)
        for i in range(self.n_frames):
            out[i] = self.get_frame(i)
        return out

    def close(self) -> None:
        """Release the reader or TIFF mapping; repeated calls have no effect.

        Arrays returned as views by get_frame/to_array must not be used after
        closing a memory-mapped stack. Make a copy to retain their values.
        """
        if self._closed:
            return
        close_reader = getattr(self.data, "close", None)
        if callable(close_reader):
            close_reader()
        mapping = getattr(self.data, "_mmap", None)
        if mapping is not None and not mapping.closed:
            mapping.close()
        self._closed = True

    def iter_frames(self):
        """Yield all frames sequentially (from disk in the case of a lazy provider)."""
        for i in range(self.n_frames):
            yield self.get_frame(i)

    # ----------------------------------------------------------
    # Loading
    # ----------------------------------------------------------

    @classmethod
    def from_path(cls, path: Union[str, Path], lazy: bool = True) -> "ImageStack":
        """Select a reader from the path type and file extension.

        Parameters
        ----------
        path
            A grayscale TIFF, a folder of TIFF/PNG/JPEG/BMP images, or an
            AVI/MP4/MOV/MKV video supported by the installed decoder.
        lazy
            For TIFFs, attempt memory mapping when True; when that raises
            ValueError or OSError, read the first series one page at a time,
            or fully when its pages do not map one-to-one to frames. False
            reads the full TIFF immediately. Folders and videos always use
            on-demand readers, regardless of this flag.

        A single colour TIFF (RGB, or gray with alpha) raises ValueError instead
        of being read as frames of the wrong shape.
        """
        p = Path(path)
        if p.is_dir():
            return cls._from_folder(p)
        suffix = p.suffix.lower()
        if suffix in _TIFF_EXTENSIONS:
            try:
                return cls._from_multipage_tiff(p, lazy=lazy)
            except (NotImplementedError, ValueError) as exc:
                if "imagecodecs" in str(exc) or "packints_decode" in str(exc):
                    raise ImageDecoderUnavailableError(
                        f"The imagecodecs decoder is unavailable for {p.name}"
                    ) from exc
                raise
        if suffix in _VIDEO_EXTENSIONS:
            return cls._from_video(p)
        raise ValueError(f"Unsupported source: {p}")

    @classmethod
    def _from_multipage_tiff(cls, path: Path, lazy: bool = True) -> "ImageStack":
        if tifffile is None:
            raise ImportError("tifffile is required to read multipage TIFFs.")
        # A colour or alpha TIFF would otherwise be read as frames of the wrong
        # shape without any error, so stop before the data is read.
        with tifffile.TiffFile(str(path)) as tif:
            samples = int(tif.pages[0].samplesperpixel)
        if samples >= 2:
            raise ValueError(
                f"Colour TIFF is not supported as a single file: {path.name} has "
                f"{samples} samples per pixel. Save it as a grayscale TIFF, or put "
                "one-page colour images in a folder and open the folder."
            )
        if lazy:
            try:
                arr = tifffile.memmap(str(path), mode="r")
            except (ValueError, OSError) as exc:
                # Compressed pages cannot be mapped. Read one page at a time
                # instead of loading the whole stack into memory.
                try:
                    provider = _TiffPageProvider(path)
                except _PagewiseReadUnavailable:
                    logger.warning("memmap failed (%s); falling back to full load.", exc)
                    arr = tifffile.imread(str(path))
                    lazy = False
                else:
                    logger.info("memmap unavailable (%s); reading pages on demand.", exc)
                    return cls(provider, source=str(path), lazy=True)
        else:
            arr = tifffile.imread(str(path))

        if arr.ndim == 2:
            arr = arr[None, ...]
        elif arr.ndim != 3:
            raise ValueError(f"Unexpected TIFF shape: {arr.shape}")

        return cls(arr, source=str(path), lazy=lazy)

    @classmethod
    def _from_folder(cls, folder: Path) -> "ImageStack":
        provider = _FolderProvider(folder)
        return cls(provider, source=str(folder), lazy=True)

    @classmethod
    def _from_video(cls, path: Path) -> "ImageStack":
        return cls(_VideoProvider(path), source=str(path), lazy=True)


# ----------------------------------------------------------
# Lazy providers
# ----------------------------------------------------------

class _VideoProvider:
    """Read video frames on demand through one cached VideoCapture cursor.

    Sequential access reads the next frame; other indices request a seek via
    ``CAP_PROP_POS_FRAMES``. Seeking depends on the codec and backend. Use this
    mutable reader from one thread at a time.
    """

    def __init__(self, path: Path) -> None:
        self.path: str = str(path)
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        self._n: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._h: int = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._w: int = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()
        if self._n <= 0 or self._h <= 0 or self._w <= 0:
            raise ValueError(
                f"Could not determine video dimensions for {path}: "
                f"n={self._n}, h={self._h}, w={self._w}"
            )
        self._cap: Optional[cv2.VideoCapture] = None
        self._cap_pos: int = -1  # Last frame index tracked by this reader.
        # (index, (dtype, channels)) of the last decoded frame.
        self._last_format: Tuple[int, Optional[Tuple[np.dtype, int]]] = (-1, None)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self._n, self._h, self._w)

    def frame_format(self, idx: int) -> Tuple[np.dtype, int]:
        """Return the decoded pixel type and channel count of frame ``idx``."""
        last_index, last_format = self._last_format
        if last_index != int(idx) or last_format is None:
            self[int(idx)]
            last_index, last_format = self._last_format
        assert last_format is not None
        return last_format

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx):
        if not isinstance(idx, (int, np.integer)):
            raise TypeError("_VideoProvider supports int indexing only.")
        i = int(idx)
        if i < 0:
            i += self._n
        if i < 0 or i >= self._n:
            raise IndexError(f"video frame index {idx} out of [0, {self._n})")

        if self._cap is None:
            self._cap = cv2.VideoCapture(self.path)
            if not self._cap.isOpened():
                raise ValueError(f"Cannot reopen video: {self.path}")
            self._cap_pos = -1

        # After the previous read(), self._cap_pos == the index we just read.
        # No seek needed if what we want next is (self._cap_pos + 1); otherwise seek.
        if self._cap_pos != i - 1:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            self._cap_pos = i - 1

        ret, frame = self._cap.read()
        if not ret:
            raise IndexError(f"Cannot read video frame {i}")
        self._cap_pos = i
        self._last_format = (i, _image_format(frame))
        return _to_grayscale_float32(frame)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            self._cap_pos = -1

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass


class _FolderProvider:
    """Read an image folder in natural filename order, one file per access.

    Construction lists matching files and reads the first to determine shape.
    Later reads check that each image has the same height and width; the pixel
    type and channel count may differ (see ``frame_format``).
    """

    def __init__(self, folder: Path) -> None:
        files = _sorted_image_files(folder)
        if not files:
            raise ValueError(f"No image files in folder: {folder}")
        first = _imread_unchanged(files[0])
        first_format = _image_format(first)
        first_gray = _to_grayscale_float32(first)
        if first_gray.ndim != 2:
            raise ValueError(
                f"Folder loader expects 2D frames; got shape {first_gray.shape}"
            )
        self._files: List[Path] = files
        self._h: int = int(first_gray.shape[0])
        self._w: int = int(first_gray.shape[1])
        # (index, (dtype, channels)) of the last decoded image.
        self._last_format: Tuple[int, Tuple[np.dtype, int]] = (0, first_format)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self._files), self._h, self._w)

    def __len__(self) -> int:
        return len(self._files)

    def _index(self, idx) -> int:
        if not isinstance(idx, (int, np.integer)):
            raise TypeError("_FolderProvider supports int indexing only.")
        i = int(idx)
        if i < 0:
            i += len(self._files)
        if i < 0 or i >= len(self._files):
            raise IndexError(f"frame index {idx} out of [0, {len(self._files)})")
        return i

    def __getitem__(self, idx):
        i = self._index(idx)
        img = _imread_unchanged(self._files[i])
        image_format = _image_format(img)
        gray = _to_grayscale_float32(img)
        if gray.shape != (self._h, self._w):
            raise ValueError(
                f"Inconsistent shape at {self._files[i]}: "
                f"{gray.shape} vs {(self._h, self._w)}"
            )
        self._last_format = (i, image_format)
        return gray

    def frame_format(self, idx: int) -> Tuple[np.dtype, int]:
        """Return the decoded pixel type and channel count of image ``idx``."""
        i = self._index(idx)
        last_index, last_format = self._last_format
        if last_index == i:
            return last_format
        return _image_format(_imread_unchanged(self._files[i]))

    def frame_name(self, idx: int) -> str:
        """Return the filename of image ``idx``."""
        return self._files[self._index(idx)].name


class _PagewiseReadUnavailable(Exception):
    """The first TIFF series does not map one page to one frame."""


class _TiffPageProvider:
    """Read the first series of a multipage TIFF one page at a time.

    Used when the file cannot be memory-mapped, for example because its pages
    are compressed. Frames follow ``series[0]``, which leaves out reduced-
    resolution pages that ``TiffFile.pages`` may also list. Only (T, H, W) and
    (H, W) series are read; other shapes raise ValueError as a full read
    would. The file stays open until ``close``. Reads are serialized.
    """

    def __init__(self, path: Path) -> None:
        self.path = str(path)
        self._lock = threading.Lock()
        self._tif = tifffile.TiffFile(self.path)
        try:
            series = self._tif.series[0]
            shape = tuple(int(n) for n in series.shape)
            if len(shape) == 2:
                n_frames, height, width = 1, shape[0], shape[1]
            elif len(shape) == 3:
                n_frames, height, width = shape
            else:
                raise ValueError(f"Unexpected TIFF shape: {shape}")
            pages = list(series.pages)
            if (
                len(pages) != n_frames
                or any(page is None for page in pages)
                or tuple(int(n) for n in pages[0].shape) != (height, width)
            ):
                raise _PagewiseReadUnavailable(self.path)
            self._pages = pages
            self._n = int(n_frames)
            self._h = int(height)
            self._w = int(width)
            self._dtype = np.dtype(series.dtype)
            # Decode one page now, so a missing decoder is reported on opening.
            self[0]
        except BaseException:
            self._tif.close()
            raise

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self._n, self._h, self._w)

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx):
        if not isinstance(idx, (int, np.integer)):
            raise TypeError("_TiffPageProvider supports int indexing only.")
        i = int(idx)
        if i < 0:
            i += self._n
        if i < 0 or i >= self._n:
            raise IndexError(f"frame index {idx} out of [0, {self._n})")
        with self._lock:
            if self._tif.filehandle.closed:
                raise ValueError("TIFF reader is closed")
            try:
                page = self._pages[i].asarray()
            except (NotImplementedError, ValueError, KeyError) as exc:
                message = str(exc)
                if "imagecodecs" in message or "packints_decode" in message:
                    raise ImageDecoderUnavailableError(
                        f"The imagecodecs decoder is unavailable for {Path(self.path).name}"
                    ) from exc
                raise
        if page.shape != (self._h, self._w):
            raise ValueError(
                f"Inconsistent page shape at {i}: {page.shape} vs {(self._h, self._w)}"
            )
        return page

    def frame_format(self, idx: int) -> Tuple[np.dtype, int]:
        return self._dtype, 1

    def close(self) -> None:
        with self._lock:
            self._tif.close()

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self._tif.close()
        except Exception:
            pass


# ----------------------------------------------------------
# Helpers
# ----------------------------------------------------------

def _sorted_image_files(folder: Path) -> List[Path]:
    """Return image files in natural numeric order (frame2 before frame10)."""
    files = [
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
    ]
    def natural_key(path: Path) -> tuple:
        chunks = re.split(r"(\d+)", path.name.casefold())
        tagged = tuple(
            (1, int(chunk), len(chunk)) if chunk.isdigit() else (0, chunk)
            for chunk in chunks
        )
        return tagged, path.name.casefold()

    return sorted(set(files), key=natural_key)


def imread_any_path(
    path: Union[str, Path], flags: int = cv2.IMREAD_UNCHANGED,
) -> Optional[np.ndarray]:
    """Decode one image file like ``cv2.imread``, for any path.

    On Windows ``cv2.imread`` cannot open a folder or file name that contains
    characters outside ASCII. The bytes are therefore read through Python's
    Unicode file API and decoded in memory. As with ``cv2.imread``, a file
    that cannot be opened, is empty, or cannot be decoded gives None.

    ``src.core.io_handler`` keeps the same reader for analysis input; the
    preprocessing package does not import ``src.core``.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return _imdecode_buffer(data, flags)


def _imdecode_buffer(data: np.ndarray, flags: int) -> Optional[np.ndarray]:
    """Decode an encoded image held in a uint8 array; None where cv2.imread gives None."""
    if data.size == 0:
        # imdecode raises on an empty buffer where imread returns None.
        return None
    try:
        return cv2.imdecode(data, flags)
    except cv2.error as exc:
        if exc.code == cv2.Error.StsNoMem:
            raise MemoryError("image decoder could not allocate memory") from exc
        return None


def _imread_unchanged(path: Path, data: Optional[bytes] = None) -> np.ndarray:
    """Read without an 8-bit conversion, using tifffile for TIFF when available.

    Colour TIFF pixels are reordered to OpenCV's BGR(A) order, as other formats are.
    An unavailable imagecodecs decoder raises ImageDecoderUnavailableError.
    Other formats use OpenCV's unchanged-depth decoder on the file's bytes.
    ``data``, when given, is the file's content already read: it is decoded
    instead of reading ``path`` again, and ``path`` only selects the decoder
    and names the file in messages.
    """
    if tifffile is not None and path.suffix.lower() in _TIFF_EXTENSIONS:
        try:
            with tifffile.TiffFile(str(path) if data is None else io.BytesIO(data)) as tif:
                series = tif.series[0]
                if len(tif.pages) != 1 or series.axes not in {"YX", "YXS"}:
                    raise ValueError(
                        f"The input image must contain one 2D frame: {path.name}"
                    )
                img = series.asarray()
        except (NotImplementedError, ValueError) as exc:
            msg = str(exc)
            if "imagecodecs" in msg or "packints_decode" in msg:
                raise ImageDecoderUnavailableError(
                    f"The imagecodecs decoder is unavailable for {path.name}"
                ) from exc
            raise
        if img.ndim == 3 and img.shape[2] in (3, 4):
            # tifffile returns the stored RGB(A) order; the grayscale conversion
            # expects OpenCV's BGR(A), as for PNG/JPEG/BMP and video frames.
            order = (2, 1, 0) if img.shape[2] == 3 else (2, 1, 0, 3)
            img = np.ascontiguousarray(img[..., order])
        return img
    if data is None:
        img = imread_any_path(path)
    else:
        img = _imdecode_buffer(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to load: {path}")
    return img


def _image_format(img: np.ndarray) -> Tuple[np.dtype, int]:
    """Return a decoded image's pixel type and channel count (0 for other shapes)."""
    if img.ndim == 2:
        return np.dtype(img.dtype), 1
    if img.ndim == 3:
        return np.dtype(img.dtype), int(img.shape[2])
    return np.dtype(img.dtype), 0


def _to_grayscale_float32(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported image channel layout: {img.shape}")
    if img.ndim != 2:
        raise ValueError(f"Expected one 2D image; got shape {img.shape}")
    return img.astype(np.float32, copy=False)
