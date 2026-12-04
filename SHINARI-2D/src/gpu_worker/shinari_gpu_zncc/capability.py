"""Query CUDA device information for the SHINARI GPU worker."""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import asdict, dataclass
from typing import Any


_AUTO = object()
_UUID_BYTE_COUNT = 16  # Size of cudaUUID_t (runtime API) and CUuuid (driver API).
_HEX_DIGITS = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class CapabilityReport:
    """Device-query result and diagnostics.

    ``available`` indicates successful device and memory queries. Kernel
    execution, workload memory needs, and DIC accuracy require separate checks.
    Uncollected device fields retain their defaults. Memory values are in bytes
    at the time of the query; free memory can change before computation starts.
    """

    available: bool
    reason_code: str
    detail: str
    python: str
    platform: str
    cupy_version: str = ""
    cuda_runtime_version: int = 0  # CUDA's integer version code; 0 if uncollected.
    device_index: int = -1
    device_name: str = ""
    gpu_uuid: str = ""  # 32 lowercase hex digits (16 bytes); "" if unknown.
    compute_capability: str = ""  # NVIDIA hardware capability as "major.minor".
    free_vram_bytes: int = 0
    total_vram_bytes: int = 0

    def to_json(self) -> str:
        """Serialize all report fields as JSON with sorted keys."""
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)


def _property(properties: Any, name: str, default: Any = None) -> Any:
    """Read a device property with either a text or byte-string key."""
    if not isinstance(properties, dict):
        return default
    return properties.get(name, properties.get(name.encode("ascii"), default))


def _driver_device_uuids(device_index: int) -> list[bytes]:
    """Read the 16-byte device UUID through the CUDA driver API.

    ``cuDeviceGetUuid_v2`` and the older ``cuDeviceGetUuid`` fill a fixed-size
    structure, so zero bytes inside the UUID are kept. Returns the value of
    each function that succeeds (normally the same bytes twice), or an empty
    list when the driver library or the functions are unavailable.
    """
    values: list[bytes] = []
    try:
        import ctypes

        if sys.platform == "win32":
            library = ctypes.WinDLL("nvcuda.dll")
        else:
            library = ctypes.CDLL("libcuda.so.1")
        initialize = library.cuInit
        initialize.argtypes = [ctypes.c_uint]
        initialize.restype = ctypes.c_int
        get_device = library.cuDeviceGet
        get_device.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        get_device.restype = ctypes.c_int
        device = ctypes.c_int(-1)
        if initialize(0) != 0 or get_device(ctypes.byref(device), int(device_index)) != 0:
            return values
        uuid_buffer = ctypes.c_ubyte * _UUID_BYTE_COUNT
        for name in ("cuDeviceGetUuid_v2", "cuDeviceGetUuid"):
            read_uuid = getattr(library, name, None)
            if read_uuid is None:
                continue
            read_uuid.argtypes = [ctypes.POINTER(uuid_buffer), ctypes.c_int]
            read_uuid.restype = ctypes.c_int
            buffer = uuid_buffer()
            if read_uuid(ctypes.byref(buffer), device) == 0:
                values.append(bytes(buffer))
    except Exception:
        return []
    return values


def _device_uuid_hex(raw_uuid: Any, device_index: int) -> str:
    """Return the device UUID as 32 lowercase hex digits, or "" if unknown.

    ``cudaDeviceProp.uuid`` is a fixed 16-byte field that may contain zero
    bytes. CuPy 14 converts it as a C string: the value ends at the first zero
    byte and, when the UUID has none, runs on into the next field, the adapter
    LUID that Windows assigns anew at every boot. Bytes after the sixteenth are
    therefore dropped. A value cut short is completed from the driver API,
    using only a driver value that starts with the bytes CuPy returned and has
    a zero byte right after them. An empty result makes the worker identify
    the device by its PCI bus ID.
    """
    if isinstance(raw_uuid, (bytes, bytearray, memoryview)):
        value = bytes(raw_uuid)
        if len(value) >= _UUID_BYTE_COUNT:
            return value[:_UUID_BYTE_COUNT].hex()
        for candidate in _driver_device_uuids(device_index):
            if (
                len(candidate) == _UUID_BYTE_COUNT
                and candidate[: len(value)] == value
                and candidate[len(value)] == 0
            ):
                return candidate.hex()
        return ""
    text = str(raw_uuid or "").strip().lower()
    if text.startswith("gpu-"):
        text = text[4:]
    text = text.replace("-", "")
    if len(text) == 2 * _UUID_BYTE_COUNT and set(text) <= _HEX_DIGITS:
        return text
    return ""


def probe_cuda(
    device_index: int = 0,
    *,
    cupy_module: Any = _AUTO,
) -> CapabilityReport:
    """Query a CUDA device through CuPy and report import or query failures.

    ``device_index`` is zero-based among devices visible to CUDA. CuPy is
    imported on demand unless ``cupy_module`` supplies a compatible module;
    None or False skips the import and returns ``cupy_missing``.
    This function reads device properties and memory without a test kernel.
    """

    base = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "platform": platform.platform(),
    }
    if cupy_module is _AUTO:
        try:
            import cupy as cupy_module  # type: ignore[no-redef]
        except Exception as exc:
            return CapabilityReport(False, "cupy_import_failed", repr(exc), **base)
    if cupy_module is None or cupy_module is False:
        return CapabilityReport(False, "cupy_missing", "CuPy is not installed", **base)
    try:
        version = str(getattr(cupy_module, "__version__", ""))
        runtime = cupy_module.cuda.runtime
        count = int(runtime.getDeviceCount())
        if device_index < 0 or device_index >= count:
            return CapabilityReport(
                False, "device_index_invalid", f"device_index={device_index}, count={count}",
                cupy_version=version,
                cuda_runtime_version=int(runtime.runtimeGetVersion()), **base,
            )
        with cupy_module.cuda.Device(device_index) as device:
            properties = runtime.getDeviceProperties(device_index)
            free_b, total_b = device.mem_info
        major = int(_property(properties, "major", 0))
        minor = int(_property(properties, "minor", 0))
        gpu_uuid = _device_uuid_hex(_property(properties, "uuid", ""), device_index)
        raw_name = _property(properties, "name", "")
        device_name = (
            bytes(raw_name).split(b"\0", 1)[0].decode("utf-8", "replace")
            if isinstance(raw_name, (bytes, bytearray, memoryview))
            else str(raw_name)
        )
        return CapabilityReport(
            True,
            "ok",
            "CUDA device query succeeded",
            cupy_version=version,
            cuda_runtime_version=int(runtime.runtimeGetVersion()),
            device_index=device_index,
            device_name=device_name,
            gpu_uuid=gpu_uuid,
            compute_capability=f"{major}.{minor}",
            free_vram_bytes=int(free_b),
            total_vram_bytes=int(total_b),
            **base,
        )
    except Exception as exc:
        return CapabilityReport(
            False,
            "cuda_probe_failed",
            repr(exc),
            cupy_version=str(getattr(cupy_module, "__version__", "")),
            **base,
        )
