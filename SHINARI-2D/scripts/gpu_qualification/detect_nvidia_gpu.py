"""Query driver-visible NVIDIA GPUs without importing or installing GPU packages.

This is a preliminary setup check, not a CUDA execution or product qualification
test. A negative result can also mean the utility or driver could not be queried.
The CLI exits successfully when it can report a result; inspect ``available``.
Query options: https://docs.nvidia.com/deploy/nvidia-smi/index.html
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Callable, Mapping


def _candidate_paths(
    environment: Mapping[str, str] | None = None,
    *,
    which: Callable[[str], str | None] = shutil.which,
) -> list[Path]:
    # Windows stores environment variable names in upper case, and only
    # os.environ itself looks them up without regard to case.  Compare upper
    # case names so that both the process environment and a supplied mapping
    # are read correctly.
    source = os.environ if environment is None else environment
    env = {str(name).upper(): str(value) for name, value in source.items()}
    candidates: list[Path] = []
    located = which("nvidia-smi")
    if located:
        candidates.append(Path(located))
    for variable in ("PROGRAMW6432", "PROGRAMFILES"):
        root = env.get(variable, "").strip()
        if root:
            candidates.append(
                Path(root) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"
            )
    system_root = env.get("SYSTEMROOT", "").strip()
    if system_root:
        candidates.append(Path(system_root) / "System32" / "nvidia-smi.exe")
    result: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(str(candidate.resolve()))
        if key not in seen:
            seen.add(key)
            result.append(candidate)
    return result


def detect_nvidia_gpu(
    environment: Mapping[str, str] | None = None,
    *,
    which: Callable[[str], str | None] = shutil.which,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    timeout_s: float = 10.0,
) -> dict:
    """Return JSON-safe inventory, with discovery/query failures as unavailable.

    ``timeout_s`` is the subprocess query timeout in seconds. ``device_count``
    counts parsed GPU records, not CUDA-ready devices; indices are driver order
    and may change after reboot. UUID and driver version are reported as text.
    """

    try:
        executable = next(
            (candidate for candidate in _candidate_paths(environment, which=which)
             if candidate.is_file()),
            None,
        )
        if executable is None:
            return {
                "available": False,
                "reason_code": "nvidia_smi_not_found",
                "detail": "NVIDIA driver utility was not found",
                "device_count": 0,
                "devices": [],
            }
        completed = runner(
            [
                str(executable),
                "--query-gpu=index,name,uuid,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(timeout_s),
            check=False,
            creationflags=(
                int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if os.name == "nt"
                else 0
            ),
        )
    except subprocess.TimeoutExpired:
        return {
            "available": False,
            "reason_code": "nvidia_smi_timeout",
            "detail": "NVIDIA driver query timed out",
            "device_count": 0,
            "devices": [],
        }
    except Exception as exc:
        return {
            "available": False,
            "reason_code": "nvidia_smi_failed",
            "detail": f"{type(exc).__name__}: {exc}",
            "device_count": 0,
            "devices": [],
        }
    if completed.returncode != 0:
        return {
            "available": False,
            "reason_code": "nvidia_driver_unavailable",
            "detail": (completed.stderr or completed.stdout)[-500:].strip(),
            "device_count": 0,
            "devices": [],
        }
    devices: list[dict[str, str | int]] = []
    try:
        for row in csv.reader(
            completed.stdout.splitlines(), skipinitialspace=True, strict=True
        ):
            fields = [field.strip() for field in row]
            if not fields or fields == [""]:
                continue
            if len(fields) != 4 or not all(fields):
                raise ValueError("Expected four nonempty GPU fields")
            index = int(fields[0])
            if index < 0:
                raise ValueError("GPU indices must be nonnegative")
            devices.append(
                {
                    "index": index,
                    "name": fields[1],
                    "uuid": fields[2].lower(),
                    "driver_version": fields[3],
                }
            )
    except (csv.Error, ValueError):
        return {
            "available": False,
            "reason_code": "nvidia_smi_invalid_response",
            "detail": "NVIDIA driver query returned an unreadable GPU inventory",
            "device_count": 0,
            "devices": [],
        }
    return {
        "available": bool(devices),
        "reason_code": "ok" if devices else "no_nvidia_gpu",
        "detail": "NVIDIA GPU detected" if devices else "No NVIDIA GPU was reported",
        "device_count": len(devices),
        "devices": devices,
    }


def main() -> int:
    print(json.dumps(detect_nvidia_gpu(), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
