"""Compare normalized paths for input/output overlap checks.

Paths are expanded and resolved without requiring them to exist. Comparisons
ignore letter case on Windows. These helpers do not modify files or detect
distinct hard links to the same file; callers use the reported overlaps to
decide whether an output location is suitable.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional, Tuple, Union


PathLike = Union[str, os.PathLike[str]]


def normalized_path(path: PathLike) -> Path:
    """Expand ``~`` and resolve an absolute path as far as possible."""

    return Path(path).expanduser().resolve(strict=False)


def path_identity(path: PathLike) -> str:
    """Return a normalized path string, lowercased on Windows."""

    return os.path.normcase(os.path.normpath(str(normalized_path(path))))


def same_path(first: PathLike, second: PathLike) -> bool:
    """Return whether two paths have the same normalized comparison key."""

    return path_identity(first) == path_identity(second)


def paths_overlap(first: PathLike, second: PathLike) -> bool:
    """Return whether normalized paths are equal or one is inside the other."""

    a = normalized_path(first)
    b = normalized_path(second)
    if same_path(a, b):
        return True
    try:
        return b.is_relative_to(a) or a.is_relative_to(b)
    except (OSError, ValueError):
        return False


def first_path_conflict(
    outputs: Iterable[PathLike],
    protected: Iterable[PathLike],
    *,
    include_output_overlap: bool = True,
) -> Optional[Tuple[Path, Path]]:
    """Return the first overlapping pair of normalized paths, or ``None``.

    When ``include_output_overlap`` is true, output/output pairs are checked
    first. Output/protected pairs are then checked in input order. A pair
    overlaps when its paths are equal or one is inside the other.
    """

    output_paths = [normalized_path(path) for path in outputs]
    protected_paths = [normalized_path(path) for path in protected]
    if include_output_overlap:
        for index, output in enumerate(output_paths):
            for other in output_paths[index + 1 :]:
                if paths_overlap(output, other):
                    return output, other
    for output in output_paths:
        for protected_path in protected_paths:
            if paths_overlap(output, protected_path):
                return output, protected_path
    return None
