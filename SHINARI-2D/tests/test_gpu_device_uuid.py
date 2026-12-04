"""Device UUID reported by the GPU worker's capability probe.

``cudaDeviceProp.uuid`` is a fixed 16-byte field that may contain zero bytes.
CuPy 14 hands it over as a C string. When the UUID has no zero byte, the value
runs on into the next field, the adapter LUID that Windows assigns anew at
every boot; when it has one, the value stops there. Up to worker 0.14.5 the
extra bytes became part of the GPU identity, so a GPU checked before a restart
was refused as a different device after it.

The tests without a device use stubs. The last test reads a real device and is
skipped where CuPy or a CUDA device is missing. In the GPU worker environment
run it with ``--noconftest`` (``tests/conftest.py`` imports PySide6).
"""

from __future__ import annotations

import ctypes
import sys

import pytest

from src.gpu_worker.shinari_gpu_zncc import capability

try:
    import cupy as cp
except ModuleNotFoundError:  # CuPy is installed only in the separate GPU environment
    cp = None
    _SKIP_REASON = "CuPy is not installed in this environment"
else:  # pragma: no cover - depends on host
    try:
        _SKIP_REASON = "" if cp.cuda.runtime.getDeviceCount() >= 1 else "no CUDA device"
    except Exception:
        _SKIP_REASON = "CUDA runtime unavailable"

_UUID = bytes.fromhex("44fb2750f2188b2620b20da12b6fe6bf")
_OTHER_UUID = bytes.fromhex("9a3c5d7e1f2b4c6d8e0fa1b2c3d4e5f6")


def _uuid_with_zero_at(position: int) -> bytes:
    """A 16-byte UUID whose first zero byte is at ``position``."""
    value = bytearray(_UUID)
    value[position] = 0
    return bytes(value)


def _no_driver(monkeypatch):
    def reader(_device_index):
        raise AssertionError("the driver API is not needed for a complete value")

    monkeypatch.setattr(capability, "_driver_device_uuids", reader)


def test_sixteen_bytes_are_kept(monkeypatch):
    _no_driver(monkeypatch)

    assert capability._device_uuid_hex(_UUID, 0) == _UUID.hex()
    assert capability._device_uuid_hex(bytearray(_UUID), 0) == _UUID.hex()
    assert capability._device_uuid_hex(memoryview(_UUID), 0) == _UUID.hex()


@pytest.mark.parametrize(
    "trailing",
    [b"\xb4\xe6", b"\x62\xe2", b"\x01", b"\xb4\xe6\x01\x02\x03\x04\x05\x06\x01"],
)
def test_bytes_after_the_sixteenth_are_dropped(monkeypatch, trailing):
    _no_driver(monkeypatch)

    assert capability._device_uuid_hex(_UUID + trailing, 0) == _UUID.hex()


@pytest.mark.parametrize("position", [0, 1, 7, 15])
def test_value_cut_at_a_zero_byte_is_completed_from_the_driver(monkeypatch, position):
    full = _uuid_with_zero_at(position)
    asked = []

    def reader(device_index):
        asked.append(device_index)
        return [full, full]

    monkeypatch.setattr(capability, "_driver_device_uuids", reader)

    assert capability._device_uuid_hex(full[:position], 3) == full.hex()
    assert asked == [3]


def test_driver_value_that_does_not_continue_the_cut_value_is_not_used(monkeypatch):
    full = _uuid_with_zero_at(5)
    monkeypatch.setattr(capability, "_driver_device_uuids", lambda _index: [_OTHER_UUID])
    assert capability._device_uuid_hex(full[:5], 0) == ""

    # Same leading bytes, but no zero byte where the value was cut.
    monkeypatch.setattr(capability, "_driver_device_uuids", lambda _index: [_UUID])
    assert capability._device_uuid_hex(_UUID[:5], 0) == ""

    # A second driver value may match when the first does not.
    monkeypatch.setattr(capability, "_driver_device_uuids", lambda _index: [_OTHER_UUID, full])
    assert capability._device_uuid_hex(full[:5], 0) == full.hex()

    # A driver value of another length is ignored.
    monkeypatch.setattr(capability, "_driver_device_uuids", lambda _index: [full[:8]])
    assert capability._device_uuid_hex(full[:5], 0) == ""


def test_cut_value_without_the_driver_gives_no_uuid(monkeypatch):
    monkeypatch.setattr(capability, "_driver_device_uuids", lambda _index: [])

    assert capability._device_uuid_hex(_uuid_with_zero_at(5)[:5], 0) == ""
    assert capability._device_uuid_hex(b"", 0) == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("GPU-44fb2750-f218-8b26-20b2-0da12b6fe6bf", _UUID.hex()),
        ("  44FB2750F2188B2620B20DA12B6FE6BF\n", _UUID.hex()),
        ("44fb2750-f218-8b26-20b2-0da12b6fe6bf", _UUID.hex()),
        ("44fb2750f2188b2620b20da12b6fe6bfb4e6", ""),
        ("44fb2750f2188b26", ""),
        ("gpu-not-a-uuid", ""),
        ("", ""),
        (None, ""),
    ],
)
def test_text_values_are_normalized_or_dropped(monkeypatch, raw, expected):
    _no_driver(monkeypatch)

    assert capability._device_uuid_hex(raw, 0) == expected


def _fake_cupy(raw_uuid):
    class Runtime:
        @staticmethod
        def getDeviceCount():
            return 1

        @staticmethod
        def runtimeGetVersion():
            return 13020

        @staticmethod
        def getDeviceProperties(_index):
            return {"name": b"NVIDIA Test GPU\0", "major": 8, "minor": 9, "uuid": raw_uuid}

    class Device:
        mem_info = (8 * 1024**3, 16 * 1024**3)

        def __init__(self, index):
            assert index == 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    class Cuda:
        runtime = Runtime()

    Cuda.Device = Device

    class CuPy:
        __version__ = "14.2.0"
        cuda = Cuda()

    return CuPy()


def test_probe_reports_the_same_uuid_before_and_after_a_restart(monkeypatch):
    _no_driver(monkeypatch)
    # The same device with the adapter LUID of two different boots.
    before = capability.probe_cuda(cupy_module=_fake_cupy(_UUID + b"\x62\xe2"))
    after = capability.probe_cuda(cupy_module=_fake_cupy(_UUID + b"\xb4\xe6"))

    assert before.available and after.available
    assert before.gpu_uuid == after.gpu_uuid == _UUID.hex()
    assert before == after


def test_probe_still_tells_two_devices_apart(monkeypatch):
    _no_driver(monkeypatch)
    first = capability.probe_cuda(cupy_module=_fake_cupy(_UUID + b"\xb4\xe6"))
    second = capability.probe_cuda(cupy_module=_fake_cupy(_OTHER_UUID + b"\xb4\xe6"))

    assert first.gpu_uuid == _UUID.hex()
    assert second.gpu_uuid == _OTHER_UUID.hex()
    assert first.gpu_uuid != second.gpu_uuid


def test_probe_completes_a_uuid_that_contains_a_zero_byte(monkeypatch):
    full = _uuid_with_zero_at(3)
    monkeypatch.setattr(capability, "_driver_device_uuids", lambda _index: [full])

    report = capability.probe_cuda(cupy_module=_fake_cupy(full[:3]))

    assert report.available
    assert report.gpu_uuid == full.hex()


class _FakeDriver:
    """Stands in for the CUDA driver library loaded through ctypes."""

    def __init__(self, uuid, *, init_status=0, device_status=0, v2_status=0, has_v2=True, has_v1=True):
        self._uuid = uuid
        self._init_status = init_status
        self._device_status = device_status
        self._v2_status = v2_status
        self.ordinals = []
        if has_v2:
            self.cuDeviceGetUuid_v2 = self._function(self._read_v2)
        if has_v1:
            self.cuDeviceGetUuid = self._function(self._read_v1)
        self.cuInit = self._function(lambda _flags: self._init_status)
        self.cuDeviceGet = self._function(self._get_device)

    @staticmethod
    def _function(body):
        # ctypes functions accept argtypes and restype; a plain function object does too.
        def call(*args):
            return body(*args)

        return call

    def _get_device(self, device, ordinal):
        self.ordinals.append(ordinal)
        if self._device_status == 0:
            device._obj.value = 7
        return self._device_status

    def _fill(self, buffer, device):
        assert getattr(device, "value", device) == 7
        for index, byte in enumerate(self._uuid):
            buffer._obj[index] = byte

    def _read_v2(self, buffer, device):
        if self._v2_status == 0:
            self._fill(buffer, device)
        return self._v2_status

    def _read_v1(self, buffer, device):
        self._fill(buffer, device)
        return 0


def _install_driver(monkeypatch, library):
    loader = "WinDLL" if sys.platform == "win32" else "CDLL"

    def load(_name):
        if isinstance(library, Exception):
            raise library
        return library

    monkeypatch.setattr(ctypes, loader, load, raising=False)


def test_driver_reader_keeps_zero_bytes_and_reads_both_functions(monkeypatch):
    full = _uuid_with_zero_at(2)
    library = _FakeDriver(full)
    _install_driver(monkeypatch, library)

    assert capability._driver_device_uuids(1) == [full, full]
    assert library.ordinals == [1]


def test_driver_reader_uses_the_function_that_is_present_and_succeeds(monkeypatch):
    _install_driver(monkeypatch, _FakeDriver(_UUID, has_v2=False))
    assert capability._driver_device_uuids(0) == [_UUID]

    _install_driver(monkeypatch, _FakeDriver(_UUID, has_v1=False))
    assert capability._driver_device_uuids(0) == [_UUID]

    _install_driver(monkeypatch, _FakeDriver(_UUID, v2_status=1))
    assert capability._driver_device_uuids(0) == [_UUID]


@pytest.mark.parametrize(
    "library",
    [
        OSError("driver library not found"),
        _FakeDriver(_UUID, init_status=100),
        _FakeDriver(_UUID, device_status=101),
        _FakeDriver(_UUID, has_v2=False, has_v1=False),
    ],
)
def test_driver_reader_returns_nothing_when_the_driver_cannot_answer(monkeypatch, library):
    _install_driver(monkeypatch, library)

    assert capability._driver_device_uuids(0) == []


@pytest.mark.skipif(bool(_SKIP_REASON), reason=_SKIP_REASON or "CUDA device available")
def test_real_device_uuid_has_sixteen_bytes_and_matches_the_driver():  # pragma: no cover - needs a GPU
    raw = bytes(cp.cuda.runtime.getDeviceProperties(0)["uuid"])
    driver_values = {value.hex() for value in capability._driver_device_uuids(0)}

    first = capability.probe_cuda()
    second = capability.probe_cuda()

    assert first.available and second.available
    assert len(first.gpu_uuid) == 32
    assert first.gpu_uuid == second.gpu_uuid
    assert driver_values, "the CUDA driver API returned no device UUID"
    assert first.gpu_uuid in driver_values
    if len(raw) >= 16:
        assert first.gpu_uuid == raw[:16].hex()
