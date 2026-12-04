"""Worker identifiers for startup checks and GPU validation records.

``qualification_id`` labels the ZNCC, progressive (alone and combined with the
carry-over), reference-state, carry-over and IC-GN (affine and quadratic shape
function) workload.
Validation results are stored
separately.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path


# Host readers in core/gpu_execution.py and gpu/worker_client.py use
# ast.literal_eval for these constants; keep their values as plain literals.
IDENTITY_SCHEMA_VERSION = 1
PACKAGE_ID = "shinari-gpu-zncc"
PACKAGE_VERSION = "0.14.6"
# Build label; source_hash separately records the package's Python source.
BUILD_ID = "shinari-gpu-zncc-0.14.6-20261202"
QUALIFICATION_ID = "shinari-zncc-reference-modes-v15"


@lru_cache(maxsize=1)
def package_source_hash() -> str:
    """Return a cached SHA-256 of the package's on-disk Python source.

    The digest includes sorted relative paths and raw ``.py`` file bytes,
    including comments. Dependencies outside this package are excluded.
    Both host readers recompute this digest; keep their algorithms identical.
    """

    package_root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for source in sorted(package_root.rglob("*.py")):
        relative = source.relative_to(package_root).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        digest.update(source.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def runtime_identity() -> dict[str, int | str]:
    """Return a new identity dict containing the cached source hash."""

    return {
        "schema_version": IDENTITY_SCHEMA_VERSION,
        "package": PACKAGE_ID,
        "version": PACKAGE_VERSION,
        "build_id": BUILD_ID,
        "qualification_id": QUALIFICATION_ID,
        "source_hash": package_source_hash(),
    }


__all__ = [
    "BUILD_ID",
    "IDENTITY_SCHEMA_VERSION",
    "PACKAGE_ID",
    "PACKAGE_VERSION",
    "QUALIFICATION_ID",
    "package_source_hash",
    "runtime_identity",
]
