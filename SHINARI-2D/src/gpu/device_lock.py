"""Coordinate GPU use between processes that share a SHINARI lock file.

The default file is under the current user's LOCALAPPDATA directory. This
coordinates participating SHINARI processes, not all users or applications
accessing the GPU. Windows locks the first byte; the Unix branch uses flock.
The file remains after release. Ownership depends on the operating-system
lock, not on file existence.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO


class GPUDeviceBusyError(RuntimeError):
    """The SHINARI coordination lock could not be acquired."""


def default_device_lock_path(device_index: int = 0) -> Path:
    """Return the per-user lock path for a device index, without probing a GPU.

    ``LOCALAPPDATA`` must be set. The index identifies the file name; the
    function does not select or validate a physical device.
    """
    if isinstance(device_index, bool) or int(device_index) < 0:
        raise ValueError("device_index must be a non-negative integer")
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if not local_app_data:
        raise RuntimeError("LOCALAPPDATA is required for the SHINARI GPU lock")
    return (
        Path(local_app_data)
        / "SHINARI-GPU"
        / "locks"
        / f"device{int(device_index)}.lock"
    )


class GPUDeviceLease:
    """Hold a non-blocking OS file lock for a GPU operation.

    Use a context manager or call ``close()`` to release it. ``path=None`` uses
    the default file for device 0; callers coordinating another device must
    agree on a different path. No GPU driver operation is performed here.
    """

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = (
            Path(path).resolve()
            if path is not None
            else default_device_lock_path().resolve()
        )
        self._handle: BinaryIO | None = None

    def acquire(self) -> "GPUDeviceLease":
        """Acquire the lock without waiting; return self if already held."""
        if self._handle is not None:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        try:
            if self.path.stat().st_size < 1:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, PermissionError) as exc:
            handle.close()
            raise GPUDeviceBusyError(
                f"Could not acquire the SHINARI GPU lock: {self.path}"
            ) from exc
        self._handle = handle
        return self

    def close(self) -> None:
        """Release the lock and close its handle, leaving the file in place."""
        handle = self._handle
        self._handle = None
        if handle is None:
            return
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    def __enter__(self) -> "GPUDeviceLease":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "GPUDeviceBusyError",
    "GPUDeviceLease",
    "default_device_lock_path",
]
