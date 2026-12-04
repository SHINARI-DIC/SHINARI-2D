"""Shared single-image and folder-averaged background loader for I0 and OD steps."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.preprocess.stack_io import _imread_unchanged, _sorted_image_files, _to_grayscale_float32
from src.preprocess.steps.base import (
    BackgroundImageMissingError,
    BackgroundRangeError,
    BackgroundSizeMismatchError,
    InvalidBackgroundPixelsError,
    ensure_float32,
)


@dataclass(frozen=True)
class LoadedBackground:
    """Loaded float32 background frame together with provenance digests."""

    array: np.ndarray
    flat_array_sha256: str
    background_list_sha256: str
    file_hashes: Tuple[Dict[str, str], ...]
    selected_count: int
    total_available: int
    start_1based: int
    end_1based: int
    step: int


def select_background_files(
    bg_path: str | Path,
    *,
    start_1based: int = 1,
    end_1based: int = 0,
    step: int = 1,
    step_name: str = "optical_density",
) -> Tuple[List[Path], int, int, int]:
    """Resolve single file or sliced folder files without decoding pixels."""
    text = str(bg_path or "").strip()
    if not text:
        raise BackgroundImageMissingError(
            "Select a background image or folder", step_name=step_name, unspecified=True
        )
    path = Path(text)
    if not path.exists():
        raise BackgroundImageMissingError(
            f"Background path not found: {path}", step_name=step_name
        )
    step_val = int(step)
    start_val = int(start_1based)
    end_val = int(end_1based)
    if step_val < 1:
        raise ValueError(f"bg_step must be >= 1 (got {step_val})")

    if path.is_file():
        return [path], 1, 1, 1
    if not path.is_dir():
        raise BackgroundImageMissingError(
            f"Background path is neither a file nor a directory: {path}",
            step_name=step_name,
        )

    files = _sorted_image_files(path)
    total = len(files)
    if total == 0:
        raise BackgroundImageMissingError(
            f"No background images found in folder: {path}", step_name=step_name
        )
    eff_end = total if end_val == 0 else end_val
    if start_val < 1 or eff_end < start_val or eff_end > total:
        raise BackgroundRangeError(
            f"Background slice {start_val}..{eff_end} (step {step_val}) "
            f"is out of range for {total} files in {path}",
            total=total,
            start=start_val,
            end=eff_end,
            step=step_val,
            step_name=step_name,
        )
    selected = files[start_val - 1 : eff_end : step_val]
    if not selected:
        raise BackgroundRangeError(
            f"Background slice {start_val}..{eff_end} (step {step_val}) selected 0 files",
            total=total,
            start=start_val,
            end=eff_end,
            step=step_val,
            step_name=step_name,
        )
    return selected, total, start_val, eff_end


def load_background_snapshot(
    bg_path: str | Path,
    *,
    start_1based: int = 1,
    end_1based: int = 0,
    step: int = 1,
    strict_positive: bool = True,
    step_name: str = "optical_density",
) -> LoadedBackground:
    """Read, average (in float64), validate, and hash background file(s)."""
    selected, total, eff_start, eff_end = select_background_files(
        bg_path,
        start_1based=start_1based,
        end_1based=end_1based,
        step=step,
        step_name=step_name,
    )
    acc: Optional[np.ndarray] = None
    shape_hw: Optional[Tuple[int, int]] = None
    file_hashes: List[Dict[str, str]] = []

    for fpath in selected:
        if not fpath.exists():
            raise BackgroundImageMissingError(
                f"Background file disappeared: {fpath}", step_name=step_name
            )
        data = fpath.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        file_hashes.append({"name": fpath.name, "sha256": digest})
        frame = _to_grayscale_float32(ensure_float32(_imread_unchanged(fpath, data=data)))
        if shape_hw is None:
            shape_hw = (int(frame.shape[0]), int(frame.shape[1]))
            acc = np.zeros(shape_hw, dtype=np.float64)
        elif frame.shape != shape_hw:
            raise BackgroundSizeMismatchError(
                f"Background image shape {frame.shape} differs from {shape_hw}: {fpath.name}",
                step_name=step_name,
            )
        acc += frame.astype(np.float64, copy=False)

    assert acc is not None
    bg = (acc / np.float64(len(selected))).astype(np.float32)

    if strict_positive:
        invalid = (~np.isfinite(bg)) | (bg <= 0.0)
        invalid_count = int(np.count_nonzero(invalid))
        if invalid_count > 0:
            ys, xs = np.nonzero(invalid)
            sample_coords = tuple(
                (int(xs[k]), int(ys[k])) for k in range(min(5, len(xs)))
            )
            raise InvalidBackgroundPixelsError(
                f"Background contains {invalid_count} non-positive or non-finite pixels "
                f"(sample x,y={sample_coords})",
                invalid_count=invalid_count,
                sample_coords=sample_coords,
                step_name=step_name,
            )

    bg_contig = np.ascontiguousarray(bg, dtype=np.float32)
    flat_sha = hashlib.sha256(bg_contig.tobytes(order="C")).hexdigest()
    list_json = json.dumps(file_hashes, separators=(",", ":"), ensure_ascii=False)
    list_sha = hashlib.sha256(list_json.encode("utf-8")).hexdigest()

    return LoadedBackground(
        array=bg_contig,
        flat_array_sha256=flat_sha,
        background_list_sha256=list_sha,
        file_hashes=tuple(file_hashes),
        selected_count=len(selected),
        total_available=total,
        start_1based=eff_start,
        end_1based=eff_end,
        step=int(step),
    )


def check_background_shape(
    bg: np.ndarray,
    target_shape_hw: Tuple[int, int],
    *,
    step_name: str = "optical_density",
) -> None:
    """Validate that loaded background matches the specimen frame shape."""
    if tuple(bg.shape) != tuple(target_shape_hw):
        raise BackgroundSizeMismatchError(
            f"Background shape {bg.shape} does not match input frame shape {target_shape_hw}.",
            step_name=step_name,
        )
