"""Privacy checks distinguish personal identifiers from public metadata."""

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "capture_release_environment.py"
_SPEC = importlib.util.spec_from_file_location("capture_privacy", _SCRIPT)
assert _SPEC and _SPEC.loader
capture = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(capture)


@pytest.mark.parametrize("marker", ["win", "shin", "pip"])
def test_public_metadata_is_not_rejected_for_a_short_account_name(monkeypatch, marker):
    monkeypatch.setattr(capture, "_dynamic_private_markers", lambda: (marker,))
    capture._assert_public_safe({
        "schema": capture.SCHEMA,
        "operating_system": {"product_name": "Windows 11 Pro"},
        "packaging_tools": {"pip": "25.0"},
        "installed_packages": [{"name": "pip", "version": "25.0"}],
    })


@pytest.mark.parametrize("value", ["pip", "produced by pip", "host: pip"])
def test_fixed_identifier_exemption_does_not_apply_to_free_text(monkeypatch, value):
    monkeypatch.setattr(capture, "_dynamic_private_markers", lambda: ("pip",))
    with pytest.raises(capture.CaptureError, match="identifier"):
        capture._assert_public_safe({"description": value})


def test_unknown_package_name_matching_account_is_rejected(monkeypatch):
    monkeypatch.setattr(capture, "_dynamic_private_markers", lambda: ("example-person",))
    with pytest.raises(capture.CaptureError):
        capture._assert_public_safe({"name": "example-person"})
