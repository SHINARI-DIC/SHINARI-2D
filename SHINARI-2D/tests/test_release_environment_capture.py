"""Regression tests for release-environment reports using simulated system data."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "capture_release_environment.py"


def _load_capture_module():
    spec = importlib.util.spec_from_file_location(
        "shinari_capture_release_environment", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


capture = _load_capture_module()


def _private_windows_path(*parts: str) -> str:
    """Build an example user-profile path without writing it as one literal."""
    return chr(92).join(("C:", "Users", "alice", *parts))


def _windows_users_root() -> str:
    return chr(92).join(("C:", "Users"))


PACKAGES = {
    "numpy": "2.4.1",
    "pip": "26.2.1",
    "setuptools": "84.0.0",
    "wheel": "0.48.0",
}

AUDIT_PACKAGES = {
    "pip": "26.2.1",
    "pip-audit": "2.10.1",
    "requests": "2.34.2",
    "setuptools": "84.0.0",
    "wheel": "0.48.0",
}

PYTHON_INFO = {
    "architecture_bits": 64,
    "build": {"date": "Aug 5 2026", "number": "tags/v3.14.7:release"},
    "compiler": "MSC v.1944 64 bit (AMD64)",
    "implementation": "CPython",
    "machine": "AMD64",
    "version": "3.14.7",
    "version_info": {
        "major": 3,
        "micro": 7,
        "minor": 14,
        "release_level": "final",
        "serial": 0,
    },
}

WINDOWS_INFO = {
    "api_version": {
        "build": 26100,
        "major": 10,
        "minor": 0,
        "product_type": 1,
        "service_pack": "",
    },
    "current_build_number": 26100,
    "display_version": "24H2",
    "edition_id": "Professional",
    "full_build": "26100.4946",
    "installation_type": "Client",
    "product_name": "Windows 11 Pro",
    "update_build_revision": 4946,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_public_source(tmp_path: Path) -> SimpleNamespace:
    root = tmp_path / "public-source"
    root.mkdir(parents=True)
    commit = "a" * 40
    source_commit = root / "SOURCE_COMMIT"
    source_commit.write_text(commit + "\n", encoding="ascii")
    payload = root / "payload.txt"
    payload.write_text("public payload\n", encoding="utf-8")
    release_lock = root / "requirements-release.txt"
    release_lock.write_text(
        "\n".join(f"{name}=={version}" for name, version in sorted(PACKAGES.items()))
        + "\n",
        encoding="utf-8",
    )
    audit_lock = root / "requirements-audit.txt"
    audit_lock.write_text(
        "\n".join(
            f"{name}=={version}" for name, version in sorted(AUDIT_PACKAGES.items())
        )
        + "\n",
        encoding="utf-8",
    )
    files = []
    for path in sorted(
        (source_commit, payload, release_lock, audit_lock),
        key=lambda item: item.relative_to(root).as_posix().casefold(),
    ):
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    manifest = root / "PUBLIC_EXPORT_MANIFEST.json"
    manifest.write_text(
        json.dumps(
            {
                "source_commit": commit,
                "exporter_sha256": "b" * 64,
                "generated_at_utc": "2026-08-26T00:00:00+00:00",
                "file_count": len(files),
                "files": files,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    audit_python = tmp_path / "audit-python.exe"
    audit_python.write_bytes(b"stub")
    purelib = tmp_path / "product-purelib"
    platlib = tmp_path / "product-platlib"
    purelib.mkdir()
    platlib.mkdir()
    return SimpleNamespace(
        root=root,
        commit=commit,
        source_commit=source_commit,
        payload=payload,
        manifest=manifest,
        release_lock=release_lock,
        audit_lock=audit_lock,
        audit_python=audit_python,
        site_paths=(purelib, platlib),
    )


def _resolved_dependencies(
    packages: dict[str, str], *, reverse: bool = False
) -> list[dict[str, object]]:
    names = sorted(packages, reverse=reverse)
    return [
        {"name": name, "version": packages[name], "vulns": []}
        for name in names
    ]


def _install_success_stubs(
    monkeypatch,
    fixture: SimpleNamespace,
    *,
    packages: dict[str, str] | None = None,
    audit_mode: str = "pass",
    pip_check_returncode: int = 0,
    audit_environment_packages: dict[str, str] | None = None,
) -> list[list[str]]:
    installed = dict(PACKAGES if packages is None else packages)
    audit_installed = dict(
        AUDIT_PACKAGES
        if audit_environment_packages is None
        else audit_environment_packages
    )
    monkeypatch.setattr(capture, "_collect_python_info", lambda: dict(PYTHON_INFO))
    monkeypatch.setattr(capture, "_collect_windows_info", lambda: dict(WINDOWS_INFO))
    monkeypatch.setattr(capture, "_product_site_paths", lambda: fixture.site_paths)
    monkeypatch.setattr(
        capture, "_collect_installed_packages", lambda _paths: dict(installed)
    )
    monkeypatch.setattr(capture, "_dynamic_private_markers", lambda: ("alice", "lab-host"))

    commands: list[list[str]] = []
    audit_calls = 0
    inventory_calls = 0
    original_timestamp = capture._normalized_timestamp
    monkeypatch.setattr(
        capture, "_normalized_timestamp",
        lambda value: "2026-10-04T01:23:45Z" if value is None else original_timestamp(value),
    )

    def fake_run(
        arguments: list[str],
        timeout: int,
        *,
        environment: dict[str, str] | None = None,
    ):
        nonlocal audit_calls, inventory_calls
        commands.append(list(arguments))
        if arguments[-3:] == ["-m", "pip", "check"]:
            return subprocess.CompletedProcess(
                arguments,
                pip_check_returncode,
                stdout="No broken requirements found.\n" if pip_check_returncode == 0 else "",
                stderr=_private_windows_path("private", "pip-check.log"),
            )
        if "-c" in arguments:
            inventory_calls += 1
            rows = [
                {"name": name, "version": audit_installed[name]}
                for name in sorted(audit_installed, reverse=bool(inventory_calls % 2))
            ]
            return subprocess.CompletedProcess(
                arguments,
                0,
                stdout=json.dumps(rows),
                stderr=_private_windows_path("private", "audit-inventory.log"),
            )
        assert "pip_audit" in arguments
        assert environment is not None
        assert not any(key.upper().startswith("PIP_AUDIT_") for key in environment)
        service = arguments[arguments.index("--vulnerability-service") + 1]
        dependencies = _resolved_dependencies(installed, reverse=bool(audit_calls % 2))
        audit_calls += 1
        returncode = 0
        if audit_mode == "skip":
            dependencies[0] = {
                "name": dependencies[0]["name"],
                "skip_reason": (
                    f"metadata under {_private_windows_path()} could not be read"
                ),
            }
        elif audit_mode == "vulnerability":
            dependencies[0]["vulns"] = [
                {
                    "id": "PYSEC-2026-1",
                    "fix_versions": ["99.0"],
                    "aliases": ["CVE-2026-0001", "GHSA-abcd-1234-5678"],
                }
            ]
            returncode = 1
        elif audit_mode == "package-mismatch":
            dependencies = dependencies[:-1]
        elif audit_mode == "service-error":
            return subprocess.CompletedProcess(
                arguments,
                2,
                stdout="{}",
                stderr=f"network failed under {_private_windows_path()}",
            )
        elif audit_mode == "strict-skip":
            return subprocess.CompletedProcess(
                arguments,
                1,
                stdout="",
                stderr="strict dependency collection failure",
            )
        elif audit_mode != "pass":
            raise AssertionError(f"unknown audit mode: {audit_mode}")
        payload = {"dependencies": dependencies, "fixes": []}
        assert service in {"osv", "pypi"}
        return subprocess.CompletedProcess(
            arguments,
            returncode,
            stdout=json.dumps(payload),
            stderr=_private_windows_path("private", "audit.log"),
        )

    monkeypatch.setattr(capture, "_run_command", fake_run)
    return commands


def _capture(
    fixture: SimpleNamespace,
    output: Path,
    *,
    timestamp: str = "2026-08-26T12:34:56Z",
):
    return capture.capture_release_environment(
        source_commit_file=fixture.source_commit,
        public_manifest=fixture.manifest,
        release_lock=fixture.release_lock,
        audit_lock=fixture.audit_lock,
        audit_python=fixture.audit_python,
        output=output,
        captured_at_utc=timestamp,
    )


def test_stubbed_capture_produces_repeatable_reports_without_fixture_private_markers(monkeypatch, tmp_path):
    fixture = _write_public_source(tmp_path)
    monkeypatch.setenv("PIP_AUDIT_OSV_URL", "https://malicious.invalid/query")
    monkeypatch.setenv("PIP_AUDIT_OUTPUT", str(tmp_path / "unexpected-output.json"))
    commands = _install_success_stubs(monkeypatch, fixture)
    first_output = tmp_path / "release-environment-a.json"
    first_report = _capture(fixture, first_output)

    second_output = tmp_path / "release-environment-b.json"
    second_report = _capture(fixture, second_output)
    assert first_report == second_report
    assert first_output.read_bytes() == second_output.read_bytes()
    raw = first_output.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")

    report = json.loads(raw)
    assert report["schema"] == "shinari-2d/release-environment/1"
    assert report["captured_at_utc"] == "2026-08-26T12:34:56Z"
    assert report["vulnerability_audit"]["audited_at_utc"] == "2026-10-04T01:23:45Z"
    assert report["environment_gate"] == "pass"
    assert "release_gate" not in report
    assert report["python"] == PYTHON_INFO
    assert report["operating_system"] == WINDOWS_INFO
    assert report["installed_package_count"] == len(PACKAGES)
    assert report["installed_packages"] == [
        {"name": name, "version": PACKAGES[name]} for name in sorted(PACKAGES)
    ]
    assert report["packaging_tools"] == {
        "pip": PACKAGES["pip"],
        "setuptools": PACKAGES["setuptools"],
        "wheel": PACKAGES["wheel"],
    }
    assert report["pip_check"] == {
        "broken_requirement_count": 0,
        "status": "pass",
    }
    assert report["source"] == {
        "audit_lock_entry_count": len(AUDIT_PACKAGES),
        "audit_lock_sha256": _sha256(fixture.audit_lock),
        "public_export_manifest_file_count": 4,
        "public_export_manifest_sha256": _sha256(fixture.manifest),
        "release_lock_entry_count": len(PACKAGES),
        "release_lock_sha256": _sha256(fixture.release_lock),
        "source_commit": fixture.commit,
    }
    audits = report["vulnerability_audit"]
    assert audits["tool"] == {"name": "pip-audit", "version": "2.10.1"}
    assert [item["service"] for item in audits["results"]] == ["osv", "pypi"]
    assert all(item["audited_package_count"] == len(PACKAGES) for item in audits["results"])
    assert all(item["known_vulnerability_count"] == 0 for item in audits["results"])
    assert all(item["skipped_package_count"] == 0 for item in audits["results"])

    first_audit_outputs = capture._audit_output_paths(first_output)
    second_audit_outputs = capture._audit_output_paths(second_output)
    for service in capture.AUDIT_SERVICES:
        first_audit = first_audit_outputs[service].read_bytes()
        second_audit = second_audit_outputs[service].read_bytes()
        assert first_audit == second_audit
        audit_payload = json.loads(first_audit)
        assert audit_payload == {
            "dependencies": _resolved_dependencies(PACKAGES),
            "fixes": [],
        }
        summary = next(
            item for item in audits["results"] if item["service"] == service
        )
        assert summary["machine_readable_report_sha256"] == hashlib.sha256(
            first_audit
        ).hexdigest()

    all_evidence = raw + b"".join(
        path.read_bytes() for path in first_audit_outputs.values()
    )
    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for key, item in value.items():
                yield from strings(key)
                yield from strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)
    decoded = "\n".join(strings(report)) + "\n" + "\n".join(
        text for path in first_audit_outputs.values()
        for text in strings(json.loads(path.read_text(encoding="utf-8")))
    )
    for private in (
        "alice",
        "lab-host",
        str(fixture.audit_python),
        str(fixture.site_paths[0]),
        str(fixture.site_paths[1]),
        _windows_users_root(),
    ):
        assert private.casefold() not in decoded.casefold()
    assert not list(tmp_path.glob("*.tmp"))

    audit_commands = [command for command in commands if "pip_audit" in command]
    assert len(audit_commands) == 4
    for command in audit_commands:
        assert command[0] == str(fixture.audit_python.resolve())
        assert command[1:4] == ["-I", "-m", "pip_audit"]
        assert "--strict" in command
        assert command[command.index("--format") + 1] == "json"
        assert command[command.index("--output") + 1] == "-"
        assert command[command.index("--desc") + 1] == "off"
        assert command[command.index("--aliases") + 1] == "on"
        assert command[command.index("--progress-spinner") + 1] == "off"
        assert command[command.index("--osv-url") + 1] == capture.EXPECTED_OSV_URL
        assert "--cache-dir" in command
        paths = [
            command[index + 1]
            for index, value in enumerate(command)
            if value == "--path"
        ]
        assert paths == [str(path) for path in fixture.site_paths]
    # fake_run above checks that inherited PIP_AUDIT_* options are absent.
    assert not (tmp_path / "unexpected-output.json").exists()


def test_registry_reader_queries_only_the_allowlisted_windows_values():
    class FakeKey:
        def __enter__(self):
            return self

        def __exit__(self, _type, _value, _traceback):
            return False

    class FakeRegistry:
        HKEY_LOCAL_MACHINE = object()
        KEY_READ = 1
        KEY_WOW64_64KEY = 2

        def __init__(self):
            self.opened = []
            self.queried = []
            self.values = {
                "ProductName": "Windows 11 Pro",
                "DisplayVersion": "24H2",
                "EditionID": "Professional",
                "InstallationType": "Client",
                "CurrentBuildNumber": "26100",
                "UBR": 4946,
            }

        def OpenKey(self, hive, key, reserved, access):
            self.opened.append((hive, key, reserved, access))
            return FakeKey()

        def QueryValueEx(self, _key, name):
            self.queried.append(name)
            return self.values[name], 1

    registry = FakeRegistry()
    values = capture._read_windows_registry_values(registry)
    assert registry.queried == [name for name, _public in capture.REGISTRY_FIELDS]
    assert "RegisteredOwner" not in registry.queried
    assert values["current_build_number"] == 26100
    assert values["update_build_revision"] == 4946
    assert registry.opened[0][3] == 3


@pytest.mark.parametrize(
    ("registry_name", "build", "expected"),
    [
        ("Windows 10 Pro", 26300, "Windows 11 Pro"),
        ("Windows 10 Pro", 19045, "Windows 10 Pro"),
        ("Windows 11 Pro", 26300, "Windows 11 Pro"),
        ("Windows 100 Test", 26300, "Windows 100 Test"),
    ],
)
def test_windows_info_reports_windows_11_for_builds_from_22000(
    monkeypatch, registry_name, build, expected
):
    registry = {
        "product_name": registry_name,
        "display_version": "25H2",
        "edition_id": "Professional",
        "installation_type": "Client",
        "current_build_number": build,
        "update_build_revision": 1000,
    }
    monkeypatch.setattr(capture, "_read_windows_registry_values", lambda: dict(registry))
    monkeypatch.setattr(
        capture.sys,
        "getwindowsversion",
        lambda: SimpleNamespace(
            build=build, major=10, minor=0, product_type=1, service_pack=""
        ),
        raising=False,
    )
    info = capture._collect_windows_info()
    assert info["product_name"] == expected
    assert set(info) == set(WINDOWS_INFO)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"system_name": "Linux"}, "Windows"),
        ({"implementation_name": "pypy"}, "CPython"),
        ({"version": (3, 14, 6)}, "3.14.7"),
        ({"release_level": "candidate", "serial": 1}, "3.14.7"),
        ({"architecture_bits": 32}, "64-bit"),
    ],
)
def test_runtime_identity_fails_closed(overrides, message):
    values = {
        "system_name": "Windows",
        "implementation_name": "cpython",
        "version": (3, 14, 7),
        "release_level": "final",
        "serial": 0,
        "architecture_bits": 64,
    }
    values.update(overrides)
    with pytest.raises(capture.CaptureError, match=message):
        capture._validate_runtime_identity(**values)


def test_runtime_identity_accepts_the_release_target():
    capture._validate_runtime_identity(
        system_name="Windows",
        implementation_name="cpython",
        version=(3, 14, 7),
        release_level="final",
        serial=0,
        architecture_bits=64,
    )


@pytest.mark.parametrize(
    ("build_platform", "gil_disabled", "machine", "message"),
    [
        ("win-amd64", 0, "AMD64", None),
        ("win-amd64", 0, "ARM64", None),
        ("win-arm64", 0, "AMD64", "x64"),
        ("win-amd64", 1, "AMD64", "standard"),
        ("win-amd64", None, "AMD64", "build configuration"),
    ],
)
def test_python_build_matches_the_release_lock(
    monkeypatch, build_platform, gil_disabled, machine, message
):
    version = SimpleNamespace(
        major=3, minor=14, micro=7, releaselevel="final", serial=0
    )
    monkeypatch.setattr(
        capture,
        "sys",
        SimpleNamespace(
            version_info=version, implementation=SimpleNamespace(name="cpython")
        ),
    )
    monkeypatch.setattr(capture.struct, "calcsize", lambda _format: 8)
    monkeypatch.setattr(capture.platform, "system", lambda: "Windows")
    monkeypatch.setattr(capture.platform, "machine", lambda: machine)
    monkeypatch.setattr(
        capture.platform, "python_compiler", lambda: PYTHON_INFO["compiler"]
    )
    monkeypatch.setattr(
        capture.platform,
        "python_build",
        lambda: (PYTHON_INFO["build"]["number"], PYTHON_INFO["build"]["date"]),
    )
    monkeypatch.setattr(capture.sysconfig, "get_platform", lambda: build_platform)
    monkeypatch.setattr(capture.sysconfig, "get_config_var", lambda _name: gil_disabled)
    if message is not None:
        with pytest.raises(capture.CaptureError, match=message):
            capture._collect_python_info()
    else:
        assert capture._collect_python_info() == {**PYTHON_INFO, "machine": machine}


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("skip", "skipped packages"),
        ("vulnerability", "known vulnerabilities"),
        ("package-mismatch", "audit report packages do not match the product environment"),
        ("service-error", "could not complete"),
        ("strict-skip", "returned no JSON output"),
    ],
)
def test_audit_failures_stop_without_creating_a_sidecar(
    monkeypatch, tmp_path, mode, message
):
    fixture = _write_public_source(tmp_path)
    _install_success_stubs(monkeypatch, fixture, audit_mode=mode)
    output = tmp_path / "release-environment.json"
    with pytest.raises(capture.CaptureError, match=message):
        _capture(fixture, output)
    assert not output.exists()
    assert not any(path.exists() for path in capture._audit_output_paths(output).values())


def test_pip_check_failure_stops_without_recording_raw_output(monkeypatch, tmp_path):
    fixture = _write_public_source(tmp_path)
    _install_success_stubs(monkeypatch, fixture, pip_check_returncode=1)
    output = tmp_path / "release-environment.json"
    with pytest.raises(capture.CaptureError, match="pip check") as error:
        _capture(fixture, output)
    assert _windows_users_root() not in str(error.value)
    assert not output.exists()


@pytest.mark.parametrize(
    ("audit_packages", "message"),
    [
        ({**AUDIT_PACKAGES, "unexpected": "1.0"}, "unexpected=unexpected"),
        (
            {name: version for name, version in AUDIT_PACKAGES.items() if name != "requests"},
            "missing=requests",
        ),
        ({**AUDIT_PACKAGES, "requests": "2.34.1"}, "version-mismatch=requests"),
        ({**AUDIT_PACKAGES, "pip-audit": "2.10.0"}, "version-mismatch=pip-audit"),
    ],
)
def test_audit_environment_must_match_its_complete_lock(
    monkeypatch, tmp_path, audit_packages, message
):
    fixture = _write_public_source(tmp_path)
    commands = _install_success_stubs(
        monkeypatch,
        fixture,
        audit_environment_packages=audit_packages,
    )
    with pytest.raises(capture.CaptureError, match=message):
        _capture(fixture, tmp_path / "release-environment.json")
    assert not any("pip_audit" in command for command in commands)


def test_installed_package_set_must_match_the_complete_release_lock(
    monkeypatch, tmp_path
):
    fixture = _write_public_source(tmp_path)
    installed = {**PACKAGES, "unexpected": "1.0"}
    commands = _install_success_stubs(monkeypatch, fixture, packages=installed)
    with pytest.raises(capture.CaptureError, match="unexpected=unexpected"):
        _capture(fixture, tmp_path / "release-environment.json")
    assert commands == []


@pytest.mark.parametrize(
    "bad_lock",
    [
        "numpy>=2.4.1\npip==26.2.1\nsetuptools==84.0.0\nwheel==0.48.0\n",
        "numpy==2.4.1\npip==26.2.1\nsetuptools==84.0.0\n",
        "numpy==2.4.1\nNumPy==2.4.1\npip==26.2.1\nsetuptools==84.0.0\nwheel==0.48.0\n",
    ],
)
def test_release_lock_requires_unique_exact_pins(tmp_path, bad_lock):
    path = tmp_path / "release.lock"
    path.write_text(bad_lock, encoding="utf-8")
    with pytest.raises(capture.CaptureError):
        capture._load_release_lock(path)


@pytest.mark.parametrize(
    "bad_lock",
    [
        "pip-audit>=2.10.1\npip==26.2.1\nsetuptools==84.0.0\nwheel==0.48.0\n",
        "pip==26.2.1\nsetuptools==84.0.0\nwheel==0.48.0\n",
        "pip-audit==2.10.0\npip==26.2.1\nsetuptools==84.0.0\nwheel==0.48.0\n",
    ],
)
def test_audit_lock_requires_exact_pip_audit_2_10_1(tmp_path, bad_lock):
    path = tmp_path / "audit.lock"
    path.write_text(bad_lock, encoding="utf-8")
    with pytest.raises(capture.CaptureError):
        capture._load_audit_lock(path)


def test_invalid_source_commit_is_rejected_before_subprocess(monkeypatch, tmp_path):
    fixture = _write_public_source(tmp_path)
    fixture.source_commit.write_text("not-a-commit\n", encoding="ascii")
    monkeypatch.setattr(
        capture,
        "_run_command",
        lambda *_args, **_kwargs: pytest.fail("subprocess must not run"),
    )
    with pytest.raises(capture.CaptureError, match="SOURCE_COMMIT"):
        _capture(fixture, tmp_path / "release-environment.json")


def test_source_commit_must_be_the_record_beside_the_manifest(tmp_path):
    fixture = _write_public_source(tmp_path)
    other = tmp_path / "SOURCE_COMMIT"
    other.write_text(fixture.commit + "\n", encoding="ascii")
    with pytest.raises(capture.CaptureError, match="manifest directory"):
        capture.build_report(
            source_commit_file=other,
            public_manifest=fixture.manifest,
            release_lock=fixture.release_lock,
            audit_lock=fixture.audit_lock,
            audit_python=fixture.audit_python,
            captured_at_utc="2026-08-26T12:34:56Z",
        )


@pytest.mark.parametrize(
    ("record_name", "argument_name"),
    [
        ("requirements-release.txt", "release_lock"),
        ("requirements-audit.txt", "audit_lock"),
    ],
)
def test_locks_must_be_the_records_beside_the_manifest(
    tmp_path, record_name, argument_name
):
    fixture = _write_public_source(tmp_path)
    other = tmp_path / record_name
    other.write_bytes(getattr(fixture, argument_name).read_bytes())
    arguments = {
        "source_commit_file": fixture.source_commit,
        "public_manifest": fixture.manifest,
        "release_lock": fixture.release_lock,
        "audit_lock": fixture.audit_lock,
        "audit_python": fixture.audit_python,
        "captured_at_utc": "2026-08-26T12:34:56Z",
    }
    arguments[argument_name] = other
    with pytest.raises(capture.CaptureError, match="manifest directory"):
        capture.build_report(**arguments)


def test_manifest_rejects_source_commit_mismatch_payload_tampering_and_invalid_exporter_hash(tmp_path):
    fixture = _write_public_source(tmp_path)
    manifest = json.loads(fixture.manifest.read_text(encoding="utf-8"))
    manifest["source_commit"] = "c" * 40
    fixture.manifest.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    with pytest.raises(capture.CaptureError, match="do not match"):
        capture._load_and_verify_manifest(fixture.manifest, fixture.commit)

    fixture = _write_public_source(tmp_path / "second")
    fixture.payload.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(capture.CaptureError, match="recorded hash"):
        capture._load_and_verify_manifest(fixture.manifest, fixture.commit)

    fixture = _write_public_source(tmp_path / "third")
    manifest = json.loads(fixture.manifest.read_text(encoding="utf-8"))
    manifest["exporter_sha256"] = "invalid"
    fixture.manifest.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    with pytest.raises(capture.CaptureError, match="exporter hash"):
        capture._load_and_verify_manifest(fixture.manifest, fixture.commit)


def test_manifest_must_be_named_uniquely_and_cover_every_public_file(tmp_path):
    fixture = _write_public_source(tmp_path)
    other_manifest = fixture.root / "other-manifest.json"
    other_manifest.write_bytes(fixture.manifest.read_bytes())
    with pytest.raises(capture.CaptureError, match="PUBLIC_EXPORT_MANIFEST.json"):
        capture._load_and_verify_manifest(other_manifest, fixture.commit)

    other_manifest.unlink()
    (fixture.root / "unrecorded.txt").write_text("not manifested\n", encoding="utf-8")
    with pytest.raises(capture.CaptureError, match="complete source tree"):
        capture._load_and_verify_manifest(fixture.manifest, fixture.commit)


def test_manifest_ignores_only_root_git_checkout_metadata(tmp_path):
    normal_checkout = _write_public_source(tmp_path / "normal")
    git_directory = normal_checkout.root / ".git"
    git_directory.mkdir()
    (git_directory / "config").write_text("[core]\n", encoding="utf-8")
    capture._load_and_verify_manifest(
        normal_checkout.manifest, normal_checkout.commit
    )

    linked_checkout = _write_public_source(tmp_path / "linked")
    (linked_checkout.root / ".git").write_text(
        "gitdir: C:/checkout-control/git\n", encoding="utf-8"
    )
    capture._load_and_verify_manifest(
        linked_checkout.manifest, linked_checkout.commit
    )


def test_manifest_walk_errors_are_fail_closed(monkeypatch, tmp_path):
    fixture = _write_public_source(tmp_path)

    def denied_walk(_root, **kwargs):
        kwargs["onerror"](PermissionError("denied"))
        return iter(())

    monkeypatch.setattr(capture.os, "walk", denied_walk)
    with pytest.raises(capture.CaptureError, match="could not be enumerated"):
        capture._load_and_verify_manifest(fixture.manifest, fixture.commit)


def test_manifest_rejects_unlisted_links_and_reparse_points(monkeypatch, tmp_path):
    fixture = _write_public_source(tmp_path)
    linked_directory = fixture.root / "unlisted-link"
    linked_directory.mkdir()
    real_check = capture._is_link_or_reparse
    monkeypatch.setattr(
        capture,
        "_is_link_or_reparse",
        lambda path: path == linked_directory or real_check(path),
    )
    with pytest.raises(capture.CaptureError, match="link or reparse point"):
        capture._load_and_verify_manifest(fixture.manifest, fixture.commit)


def test_manifest_with_duplicate_json_keys_is_rejected(tmp_path):
    fixture = _write_public_source(tmp_path)
    original = fixture.manifest.read_text(encoding="utf-8")
    fixture.manifest.write_text(
        original.replace(
            "{",
            '{\n  "source_commit": "' + fixture.commit + '",',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(capture.CaptureError, match="duplicate keys"):
        capture._load_and_verify_manifest(fixture.manifest, fixture.commit)


@pytest.mark.parametrize(
    "bad_report",
    [
        {"safe": _private_windows_path("secret.txt")},
        {"safe": r"\\server\share\secret.txt"},
        {"safe": "/home/alice/secret.txt"},
        {"safe": "/tmp/public-build"},
        {"safe": "//server/share/secret.txt"},
        {"safe": "file:///private/secret.txt"},
        {"safe": "lab-host"},
        {"username": "redacted"},
        {"environment_variables": {"safe": "redacted"}},
        {"safe": "line\nbreak"},
    ],
)
def test_privacy_postscan_rejects_paths_user_host_sensitive_keys_and_controls(
    monkeypatch, bad_report
):
    monkeypatch.setattr(capture, "_dynamic_private_markers", lambda: ("alice", "lab-host"))
    with pytest.raises(capture.CaptureError):
        capture._assert_public_safe(bad_report)


def test_existing_output_is_refused_before_any_capture_work(monkeypatch, tmp_path):
    fixture = _write_public_source(tmp_path)
    output = tmp_path / "release-environment.json"
    output.write_text("preserve\n", encoding="utf-8")
    monkeypatch.setattr(
        capture,
        "build_report",
        lambda **_kwargs: pytest.fail("capture work must not start"),
    )
    with pytest.raises(capture.CaptureError, match="already exists"):
        _capture(fixture, output)
    assert output.read_text(encoding="utf-8") == "preserve\n"


def test_output_preflight_uses_lexists_for_dangling_link_paths(
    monkeypatch, tmp_path
):
    fixture = _write_public_source(tmp_path)
    output = tmp_path / "dangling-output.json"
    real_lexists = capture._path_lexists
    monkeypatch.setattr(
        capture,
        "_path_lexists",
        lambda path: path == output or real_lexists(path),
    )
    monkeypatch.setattr(
        capture,
        "build_report",
        lambda **_kwargs: pytest.fail("capture work must not start"),
    )
    with pytest.raises(capture.CaptureError, match="already exists"):
        _capture(fixture, output)


def test_existing_audit_output_is_refused_before_any_capture_work(
    monkeypatch, tmp_path
):
    fixture = _write_public_source(tmp_path)
    output = tmp_path / "release-environment.json"
    existing = capture._audit_output_paths(output)["pypi"]
    existing.write_text("preserve\n", encoding="utf-8")
    monkeypatch.setattr(
        capture,
        "build_report",
        lambda **_kwargs: pytest.fail("capture work must not start"),
    )
    with pytest.raises(capture.CaptureError, match="already exists"):
        _capture(fixture, output)
    assert existing.read_text(encoding="utf-8") == "preserve\n"


def test_output_inside_the_public_source_tree_is_refused(monkeypatch, tmp_path):
    fixture = _write_public_source(tmp_path)
    monkeypatch.setattr(
        capture,
        "build_report",
        lambda **_kwargs: pytest.fail("capture work must not start"),
    )
    with pytest.raises(capture.CaptureError, match="outside"):
        _capture(fixture, fixture.root / "release-environment.json")


def test_atomic_write_cleans_its_temporary_file_when_link_fails(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(capture, "_dynamic_private_markers", lambda: ())
    output = tmp_path / "release-environment.json"
    monkeypatch.setattr(
        capture.os,
        "link",
        lambda _source, _target: (_ for _ in ()).throw(OSError("blocked")),
    )
    with pytest.raises(capture.CaptureError, match="could not be written"):
        capture.write_report_atomic({"safe": "value"}, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".release-environment.json.*.tmp"))


def test_multi_file_publish_removes_its_own_partial_outputs_on_failure(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(capture, "_dynamic_private_markers", lambda: ())
    output = tmp_path / "release-environment.json"
    audit_outputs = capture._audit_output_paths(output)
    audit_reports = {
        service: {"dependencies": [], "fixes": []}
        for service in capture.AUDIT_SERVICES
    }
    real_link = capture.os.link
    calls = 0

    def fail_second_link(source, destination):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("blocked")
        real_link(source, destination)

    monkeypatch.setattr(capture.os, "link", fail_second_link)
    with pytest.raises(capture.CaptureError, match="could not be written"):
        capture.write_release_evidence_atomic(
            {"safe": "value"}, audit_reports, output, audit_outputs
        )
    assert not output.exists()
    assert not any(path.exists() for path in audit_outputs.values())
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_preserves_a_path_created_during_publish(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(capture, "_dynamic_private_markers", lambda: ())
    output = tmp_path / "release-environment.json"
    real_link = capture.os.link

    def create_competing_output_then_link(source, destination):
        Path(destination).write_text("preserve competing output\n", encoding="utf-8")
        real_link(source, destination)

    monkeypatch.setattr(capture.os, "link", create_competing_output_then_link)
    with pytest.raises(capture.CaptureError, match="could not be written"):
        capture.write_report_atomic({"safe": "value"}, output)
    assert output.read_text(encoding="utf-8") == "preserve competing output\n"
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_removes_published_output_if_temp_cleanup_fails(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(capture, "_dynamic_private_markers", lambda: ())
    output = tmp_path / "release-environment.json"
    real_unlink = Path.unlink
    failed_once = False

    def fail_first_temp_unlink(path, *args, **kwargs):
        nonlocal failed_once
        if path.suffix == ".tmp" and not failed_once:
            failed_once = True
            raise OSError("blocked")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_first_temp_unlink)
    with pytest.raises(capture.CaptureError, match="could not be written"):
        capture.write_report_atomic({"safe": "value"}, output)
    assert not output.exists()
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize(
    "timestamp",
    [
        "2026-08-26 12:34:56",
        "2026-08-26T12:34:56+00:00",
        "2026-02-30T12:34:56Z",
    ],
)
def test_timestamp_override_requires_one_valid_utc_format(timestamp):
    with pytest.raises(capture.CaptureError):
        capture._normalized_timestamp(timestamp)


def test_command_line_requires_the_audit_lock(tmp_path):
    with pytest.raises(SystemExit):
        capture.parse_args(
            [
                "--source-commit-file",
                str(tmp_path / "SOURCE_COMMIT"),
                "--public-manifest",
                str(tmp_path / "PUBLIC_EXPORT_MANIFEST.json"),
                "--release-lock",
                str(tmp_path / "requirements-release.txt"),
                "--audit-python",
                str(tmp_path / "audit-python.exe"),
                "--output",
                str(tmp_path / "RELEASE_ENVIRONMENT.json"),
            ]
        )


def test_main_returns_failure_without_printing_unexpected_exception_details(
    monkeypatch, capsys, tmp_path
):
    fixture = _write_public_source(tmp_path)
    monkeypatch.setattr(
        capture,
        "capture_release_environment",
        lambda **_kwargs: (_ for _ in ()).throw(
            RuntimeError(f"secret {_private_windows_path('trace')}")
        ),
    )
    result = capture.main(
        [
            "--source-commit-file",
            str(fixture.source_commit),
            "--public-manifest",
            str(fixture.manifest),
            "--release-lock",
            str(fixture.release_lock),
            "--audit-lock",
            str(fixture.audit_lock),
            "--audit-python",
            str(fixture.audit_python),
            "--output",
            str(tmp_path / "release-environment.json"),
        ]
    )
    assert result == 1
    captured = capsys.readouterr()
    assert _windows_users_root() not in captured.err
    assert "unexpected release-environment capture failure" in captured.err
