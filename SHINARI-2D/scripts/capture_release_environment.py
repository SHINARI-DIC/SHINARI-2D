"""Capture the fixed SHINARI-2D release environment for publication.

Maintainer usage: .github/workflows/release-validation.yml. This optional tool
requires standard x64 CPython 3.14.7 on Windows and a separate audit interpreter.
The audit interpreter needs network access to the OSV and PyPI vulnerability services.

The three JSON artifacts are written outside the source tree, contain allowlisted
environment and package fields, and undergo a final privacy scan. SOURCE_COMMIT
and the manifest hash identify the exported files. Passing means the recorded
package checks and known-vulnerability queries passed; it does not establish
numerical accuracy, package authenticity, or absence of unknown vulnerabilities.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import struct
import subprocess
import sys
import sysconfig
import tempfile
from typing import Any, Iterable

try:  # pragma: no cover - exercised through a stub on non-Windows hosts
    import winreg
except ImportError:  # pragma: no cover
    winreg = None  # type: ignore[assignment]


SCHEMA = "shinari-2d/release-environment/1"
EXPECTED_PYTHON = (3, 14, 7)
EXPECTED_PIP_AUDIT = "2.10.1"
EXPECTED_OSV_URL = "https://api.osv.dev/v1/query"
AUDIT_SERVICES = ("osv", "pypi")
HASH_RE = re.compile(r"[0-9a-f]{64}\Z")
COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
PACKAGE_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?\Z")
VERSION_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.!+_-]*[A-Za-z0-9])?\Z")
VULNERABILITY_ID_RE = re.compile(
    r"[A-Za-z0-9](?:[A-Za-z0-9._:+-]*[A-Za-z0-9])?\Z"
)
TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\Z")
WINDOWS_ABSOLUTE_PATH_RE = re.compile(r"(?i)(?<![A-Za-z0-9])[A-Z]:[\\/]")
UNIX_USER_PATH_RE = re.compile(r"(?i)/(?:Users|home)/")
REGISTRY_FIELDS = (
    ("ProductName", "product_name"),
    ("DisplayVersion", "display_version"),
    ("EditionID", "edition_id"),
    ("InstallationType", "installation_type"),
    ("CurrentBuildNumber", "current_build_number"),
    ("UBR", "update_build_revision"),
)
SENSITIVE_KEY_TOKENS = frozenset(
    {
        "computer",
        "cwd",
        "env",
        "environment",
        "executable",
        "home",
        "host",
        "hostname",
        "node",
        "path",
        "prefix",
        "user",
        "username",
    }
)


class CaptureError(RuntimeError):
    """Capture failure whose message contains no machine-specific details."""


def _json_object_without_duplicates(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CaptureError("a machine-readable release record has duplicate keys")
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> None:
    raise CaptureError("a machine-readable release record contains a non-finite value")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise CaptureError("a required release file could not be read") from exc
    return digest.hexdigest()


def _is_link_or_reparse(path: Path) -> bool:
    try:
        details = path.lstat()
    except OSError as exc:
        raise CaptureError("a public source-tree entry could not be inspected") from exc
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return stat.S_ISLNK(details.st_mode) or bool(
        getattr(details, "st_file_attributes", 0) & reparse_flag
    )


def _path_lexists(path: Path) -> bool:
    return os.path.lexists(path)


def _canonicalize_name(name: str) -> str:
    if not isinstance(name, str) or not PACKAGE_NAME_RE.fullmatch(name):
        raise CaptureError("an installed distribution has an invalid package name")
    return re.sub(r"[-_.]+", "-", name).lower()


def _validated_version(version: str) -> str:
    if not isinstance(version, str) or not VERSION_RE.fullmatch(version):
        raise CaptureError("an installed distribution has an invalid version")
    return version


def _validated_identifier(value: str) -> str:
    if not isinstance(value, str) or not VULNERABILITY_ID_RE.fullmatch(value):
        raise CaptureError("the vulnerability audit returned an invalid identifier")
    return value


def _normalized_timestamp(value: str | None) -> str:
    if value is None:
        return datetime.now(timezone.utc).replace(microsecond=0).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    if not TIMESTAMP_RE.fullmatch(value):
        raise CaptureError("the capture timestamp must use YYYY-MM-DDTHH:MM:SSZ")
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise CaptureError("the capture timestamp is not a valid UTC date") from exc
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_source_commit(path: Path) -> str:
    try:
        text = path.read_text(encoding="ascii")
    except (OSError, UnicodeError) as exc:
        raise CaptureError("SOURCE_COMMIT could not be read as ASCII") from exc
    if not re.fullmatch(r"[0-9a-f]{40}\n?", text):
        raise CaptureError("SOURCE_COMMIT is not one full lowercase commit identifier")
    return text.rstrip("\n")


def _assert_public_source_record_locations(
    source_commit_file: Path,
    public_manifest: Path,
    release_lock: Path,
    audit_lock: Path,
) -> None:
    records = (
        (source_commit_file, "SOURCE_COMMIT"),
        (release_lock, "requirements-release.txt"),
        (audit_lock, "requirements-audit.txt"),
    )
    try:
        root = public_manifest.parent.resolve(strict=True)
        for supplied_path, required_name in records:
            supplied = supplied_path.resolve(strict=True)
            expected = (root / required_name).resolve(strict=True)
            if supplied != expected:
                raise CaptureError(
                    f"{required_name} must come from the public manifest directory"
                )
    except CaptureError:
        raise
    except OSError as exc:
        raise CaptureError("the public source records are unavailable") from exc


def _safe_manifest_relative_path(value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise CaptureError("the public manifest contains an invalid file path")
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or any(part in {"", ".", ".."} for part in relative.parts)
        or relative.as_posix() != value
    ):
        raise CaptureError("the public manifest contains an unsafe file path")
    return value


def _load_and_verify_manifest(path: Path, source_commit: str) -> dict[str, object]:
    if path.name != "PUBLIC_EXPORT_MANIFEST.json":
        raise CaptureError("the public manifest must be PUBLIC_EXPORT_MANIFEST.json")
    try:
        raw = path.read_bytes()
        manifest = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_json_object_without_duplicates,
            parse_constant=_reject_json_constant,
        )
    except CaptureError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CaptureError("PUBLIC_EXPORT_MANIFEST.json is unreadable or invalid") from exc
    if not isinstance(manifest, dict) or set(manifest) != {
        "source_commit",
        "exporter_sha256",
        "generated_at_utc",
        "file_count",
        "files",
    }:
        raise CaptureError("the public manifest schema is not the expected schema")
    if manifest["source_commit"] != source_commit:
        raise CaptureError("SOURCE_COMMIT and the public manifest do not match")
    if not isinstance(manifest["exporter_sha256"], str) or not HASH_RE.fullmatch(
        manifest["exporter_sha256"]
    ):
        raise CaptureError("the public manifest exporter hash is invalid")
    generated_at = manifest["generated_at_utc"]
    if not isinstance(generated_at, str):
        raise CaptureError("the public manifest generation timestamp is invalid")
    try:
        generated_datetime = datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CaptureError("the public manifest generation timestamp is invalid") from exc
    if (
        generated_datetime.tzinfo is None
        or generated_datetime.utcoffset() != timezone.utc.utcoffset(None)
    ):
        raise CaptureError("the public manifest generation timestamp is not UTC")

    file_count = manifest["file_count"]
    files = manifest["files"]
    if (
        not isinstance(file_count, int)
        or isinstance(file_count, bool)
        or file_count < 1
        or not isinstance(files, list)
        or file_count != len(files)
    ):
        raise CaptureError("the public manifest file count is invalid")

    root = path.parent.resolve()
    observed_paths: list[str] = []
    observed_path_keys: set[str] = set()
    source_record_found = False
    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "sha256", "bytes"}:
            raise CaptureError("the public manifest contains an invalid file record")
        relative = _safe_manifest_relative_path(item["path"])
        expected_hash = item["sha256"]
        expected_bytes = item["bytes"]
        if not isinstance(expected_hash, str) or not HASH_RE.fullmatch(expected_hash):
            raise CaptureError("the public manifest contains an invalid file hash")
        if (
            not isinstance(expected_bytes, int)
            or isinstance(expected_bytes, bool)
            or expected_bytes < 0
        ):
            raise CaptureError("the public manifest contains an invalid file size")
        relative_key = relative.casefold()
        if relative_key in observed_path_keys:
            raise CaptureError("the public manifest contains a duplicate file path")
        observed_paths.append(relative)
        observed_path_keys.add(relative_key)

        candidate = root.joinpath(*PurePosixPath(relative).parts)
        if _is_link_or_reparse(candidate):
            raise CaptureError("the public manifest contains a link or reparse point")
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise CaptureError("a file listed by the public manifest is missing") from exc
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise CaptureError("a public manifest file resolves outside the source tree")
        try:
            actual_bytes = resolved.stat().st_size
        except OSError as exc:
            raise CaptureError("a public manifest file could not be inspected") from exc
        if actual_bytes != expected_bytes or _sha256_file(resolved) != expected_hash:
            raise CaptureError("a public manifest file does not match its recorded hash")
        if relative == "SOURCE_COMMIT":
            source_record_found = True

    # Manifest records are in case-insensitive path order (setup.ps1 comes
    # before SOURCE_COMMIT); a case-sensitive check would reject valid records.
    if observed_paths != sorted(observed_paths, key=str.casefold):
        raise CaptureError("the public manifest file records are not sorted")
    if not source_record_found:
        raise CaptureError("the public manifest does not include SOURCE_COMMIT")

    try:
        manifest_resolved = path.resolve(strict=True)
        actual_paths: list[str] = []

        def fail_walk(error: OSError) -> None:
            raise error

        for directory, directory_names, file_names in os.walk(
            root,
            topdown=True,
            followlinks=False,
            onerror=fail_walk,
        ):
            current = Path(directory)
            if current == root:
                # A checked-out public repository necessarily adds Git metadata
                # after the export manifest was created.  Ignore only that root
                # control entry; every other source-tree file remains covered.
                directory_names[:] = [
                    name for name in directory_names if name.casefold() != ".git"
                ]
                file_names = [
                    name for name in file_names if name.casefold() != ".git"
                ]
            for name in directory_names:
                if _is_link_or_reparse(current / name):
                    raise CaptureError(
                        "the public source tree contains a link or reparse point"
                    )
            for name in file_names:
                candidate = current / name
                if _is_link_or_reparse(candidate):
                    raise CaptureError(
                        "the public source tree contains a link or reparse point"
                    )
                if candidate.resolve(strict=True) != manifest_resolved:
                    actual_paths.append(candidate.relative_to(root).as_posix())
    except OSError as exc:
        raise CaptureError("the public source tree could not be enumerated") from exc
    if sorted(actual_paths, key=str.casefold) != observed_paths:
        raise CaptureError("the public manifest does not cover the complete source tree")
    return {
        "file_count": file_count,
        "sha256": _sha256_bytes(raw),
    }


def _load_exact_lock(
    path: Path,
    *,
    lock_label: str,
) -> tuple[dict[str, str], str]:
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise CaptureError(
            f"the {lock_label} lock is unreadable or is not UTF-8"
        ) from exc

    packages: dict[str, str] = {}
    for line_number, raw_line in enumerate(text.splitlines(), 1):
        if not raw_line or raw_line.startswith("#"):
            continue
        if raw_line != raw_line.strip() or raw_line.count("==") != 1:
            raise CaptureError(
                f"the {lock_label} lock line {line_number} is not an exact pin"
            )
        name, version = raw_line.split("==", 1)
        canonical = _canonicalize_name(name)
        validated = _validated_version(version)
        if canonical in packages:
            raise CaptureError(f"the {lock_label} lock contains a duplicate package")
        packages[canonical] = validated
    if not packages:
        raise CaptureError(f"the {lock_label} lock contains no packages")
    for tool in ("pip", "setuptools", "wheel"):
        if tool not in packages:
            raise CaptureError(
                f"the {lock_label} lock omits a required packaging tool"
            )
    return packages, _sha256_bytes(raw)


def _load_release_lock(path: Path) -> tuple[dict[str, str], str]:
    return _load_exact_lock(path, lock_label="release")


def _load_audit_lock(path: Path) -> tuple[dict[str, str], str]:
    packages, digest = _load_exact_lock(path, lock_label="audit")
    if packages.get("pip-audit") != EXPECTED_PIP_AUDIT:
        raise CaptureError(
            f"the audit lock must pin pip-audit {EXPECTED_PIP_AUDIT}"
        )
    return packages, digest


def _product_site_paths() -> tuple[Path, ...]:
    configured = sysconfig.get_paths()
    paths: list[Path] = []
    seen: set[str] = set()
    for key in ("purelib", "platlib"):
        value = configured.get(key)
        if not isinstance(value, str) or not value:
            raise CaptureError("the product Python did not expose its package directories")
        candidate = Path(value)
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise CaptureError("a product Python package directory is unavailable") from exc
        if not resolved.is_dir():
            raise CaptureError("a product Python package directory is not a directory")
        key_value = os.path.normcase(str(resolved))
        if key_value not in seen:
            seen.add(key_value)
            paths.append(resolved)
    if not paths:
        raise CaptureError("no product Python package directory was found")
    return tuple(paths)


def _collect_installed_packages(site_paths: Iterable[Path]) -> dict[str, str]:
    try:
        distributions = importlib.metadata.distributions(
            path=[str(path) for path in site_paths]
        )
        packages: dict[str, str] = {}
        for distribution in distributions:
            display_name = distribution.metadata.get("Name")
            if not display_name:
                raise CaptureError("an installed distribution has no package name")
            canonical = _canonicalize_name(display_name)
            version = _validated_version(distribution.version)
            if canonical in packages:
                raise CaptureError("the product environment contains a duplicate package")
            packages[canonical] = version
    except CaptureError:
        raise
    except Exception as exc:
        raise CaptureError("the installed package set could not be enumerated") from exc
    if not packages:
        raise CaptureError("the product environment contains no installed packages")
    return packages


def _assert_exact_package_set(
    installed: dict[str, str],
    locked: dict[str, str],
    *,
    environment_label: str = "installed",
    lock_label: str = "release lock",
) -> None:
    if installed == locked:
        return
    missing = sorted(set(locked) - set(installed))
    unexpected = sorted(set(installed) - set(locked))
    mismatched = sorted(
        name
        for name in set(installed) & set(locked)
        if installed[name] != locked[name]
    )
    details = []
    if missing:
        details.append("missing=" + ",".join(missing))
    if unexpected:
        details.append("unexpected=" + ",".join(unexpected))
    if mismatched:
        details.append("version-mismatch=" + ",".join(mismatched))
    raise CaptureError(
        f"{environment_label} packages do not match the {lock_label}: "
        + "; ".join(details)
    )


def _validate_runtime_identity(
    *,
    system_name: str,
    implementation_name: str,
    version: tuple[int, int, int],
    release_level: str,
    serial: int,
    architecture_bits: int,
) -> None:
    if system_name != "Windows":
        raise CaptureError("release capture requires Windows")
    if implementation_name.casefold() != "cpython":
        raise CaptureError("release capture requires CPython")
    if version != EXPECTED_PYTHON or release_level != "final" or serial != 0:
        raise CaptureError("release capture requires final CPython 3.14.7")
    if architecture_bits != 64:
        raise CaptureError("release capture requires a 64-bit Python")


def _collect_python_info() -> dict[str, object]:
    version_info = sys.version_info
    bits = struct.calcsize("P") * 8
    _validate_runtime_identity(
        system_name=platform.system(),
        implementation_name=sys.implementation.name,
        version=(version_info.major, version_info.minor, version_info.micro),
        release_level=version_info.releaselevel,
        serial=version_info.serial,
        architecture_bits=bits,
    )
    # Build metadata distinguishes the interpreter ABI, including a free-threaded
    # build whose GIL happens to be enabled in the current process.
    if sysconfig.get_platform() != "win-amd64":
        raise CaptureError("release capture requires an x64 Python build")
    gil_disabled = sysconfig.get_config_var("Py_GIL_DISABLED")
    if gil_disabled is None:
        raise CaptureError("the Python build configuration could not be identified")
    if gil_disabled != 0:
        raise CaptureError("release capture requires a standard CPython build")
    machine = platform.machine().strip()
    compiler = platform.python_compiler().strip()
    build_number, build_date = (
        value.strip() for value in platform.python_build()
    )
    runtime_values = (machine, compiler, build_number, build_date)
    if (
        any(not value or len(value) > 200 for value in runtime_values)
        or any(
            any(ord(character) < 32 for character in value)
            for value in runtime_values
        )
    ):
        raise CaptureError("the Python build or architecture could not be identified")
    return {
        "architecture_bits": bits,
        "build": {"date": build_date, "number": build_number},
        "compiler": compiler,
        "implementation": "CPython",
        "machine": machine,
        "version": ".".join(str(part) for part in EXPECTED_PYTHON),
        "version_info": {
            "major": version_info.major,
            "micro": version_info.micro,
            "minor": version_info.minor,
            "release_level": version_info.releaselevel,
            "serial": version_info.serial,
        },
    }


def _clean_registry_text(value: object) -> str:
    if not isinstance(value, str):
        raise CaptureError("a required Windows registry value is not text")
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 200 or any(ord(char) < 32 for char in cleaned):
        raise CaptureError("a required Windows registry value is invalid")
    return cleaned


def _read_windows_registry_values(registry_module: Any = None) -> dict[str, object]:
    registry = winreg if registry_module is None else registry_module
    if registry is None:
        raise CaptureError("the Windows registry module is unavailable")
    access = registry.KEY_READ | getattr(registry, "KEY_WOW64_64KEY", 0)
    try:
        with registry.OpenKey(
            registry.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Windows NT\CurrentVersion",
            0,
            access,
        ) as key:
            values = {
                public_name: registry.QueryValueEx(key, registry_name)[0]
                for registry_name, public_name in REGISTRY_FIELDS
            }
    except OSError as exc:
        raise CaptureError("required Windows version registry values are unavailable") from exc

    for field in ("product_name", "display_version", "edition_id", "installation_type"):
        values[field] = _clean_registry_text(values[field])
    build_text = _clean_registry_text(str(values["current_build_number"]))
    if not build_text.isdecimal():
        raise CaptureError("the Windows build number is invalid")
    ubr = values["update_build_revision"]
    if isinstance(ubr, bool) or not isinstance(ubr, (int, str)):
        raise CaptureError("the Windows update build revision is invalid")
    ubr_text = str(ubr).strip()
    if not ubr_text.isdecimal():
        raise CaptureError("the Windows update build revision is invalid")
    values["current_build_number"] = int(build_text)
    values["update_build_revision"] = int(ubr_text)
    return values


_WINDOWS_10_PREFIX = re.compile(r"Windows 10(?=\s|$)")


def _windows_product_name(product_name: str, build: int) -> str:
    # Windows 11 keeps "Windows 10" in this registry value; builds from 22000
    # are Windows 11.
    if build >= 22000 and _WINDOWS_10_PREFIX.match(product_name):
        return "Windows 11" + product_name[len("Windows 10"):]
    return product_name


def _collect_windows_info() -> dict[str, object]:
    registry = _read_windows_registry_values()
    try:
        api = sys.getwindowsversion()
    except AttributeError as exc:
        raise CaptureError("the Windows version API is unavailable") from exc
    api_build = int(api.build)
    if api_build != registry["current_build_number"]:
        raise CaptureError("the Windows API and registry build numbers do not match")
    service_pack = str(getattr(api, "service_pack", "")).strip()
    return {
        "api_version": {
            "build": api_build,
            "major": int(api.major),
            "minor": int(api.minor),
            "product_type": int(getattr(api, "product_type", 0)),
            "service_pack": service_pack,
        },
        "current_build_number": registry["current_build_number"],
        "display_version": registry["display_version"],
        "edition_id": registry["edition_id"],
        "full_build": (
            f"{registry['current_build_number']}."
            f"{registry['update_build_revision']}"
        ),
        "installation_type": registry["installation_type"],
        "product_name": _windows_product_name(
            registry["product_name"], registry["current_build_number"]
        ),
        "update_build_revision": registry["update_build_revision"],
    }


def _run_command(
    arguments: list[str],
    timeout: int,
    *,
    environment: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            arguments,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            env=environment,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CaptureError("a release-environment subprocess could not complete") from exc


def _run_pip_check() -> dict[str, object]:
    completed = _run_command(
        [sys.executable, "-I", "-m", "pip", "check"], timeout=120
    )
    if completed.returncode != 0:
        raise CaptureError("pip check reported a dependency conflict")
    return {"broken_requirement_count": 0, "status": "pass"}


def _validate_audit_python(path: Path) -> Path:
    try:
        resolved = path.resolve(strict=True)
        product = Path(sys.executable).resolve(strict=True)
    except OSError as exc:
        raise CaptureError("the audit interpreter is unavailable") from exc
    if not resolved.is_file():
        raise CaptureError("the audit interpreter is not a file")
    try:
        same = os.path.samefile(resolved, product)
    except OSError:
        same = os.path.normcase(str(resolved)) == os.path.normcase(str(product))
    if same:
        raise CaptureError("pip-audit must run in a separate environment")
    return resolved


def _collect_audit_installed_packages(audit_python: Path) -> dict[str, str]:
    command = [
        str(audit_python),
        "-I",
        "-c",
        (
            "import importlib.metadata as m, json; "
            "print(json.dumps([{'name': d.metadata.get('Name'), "
            "'version': d.version} for d in m.distributions()]))"
        ),
    ]
    completed = _run_command(command, timeout=30)
    if completed.returncode != 0:
        raise CaptureError("the audit environment package inventory could not complete")
    try:
        rows = json.loads(
            completed.stdout,
            object_pairs_hook=_json_object_without_duplicates,
            parse_constant=_reject_json_constant,
        )
    except CaptureError:
        raise
    except json.JSONDecodeError as exc:
        raise CaptureError(
            "the audit environment package inventory returned invalid JSON"
        ) from exc
    if not isinstance(rows, list) or not rows:
        raise CaptureError("the audit environment package inventory is empty or invalid")

    packages: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"name", "version"}:
            raise CaptureError("the audit environment package inventory is invalid")
        name = _canonicalize_name(row["name"])
        version = _validated_version(row["version"])
        if name in packages:
            raise CaptureError("the audit environment contains a duplicate package")
        packages[name] = version
    return packages


def _parse_audit_payload(
    raw_output: str,
    *,
    service: str,
    installed: dict[str, str],
) -> tuple[dict[str, object], dict[str, object]]:
    try:
        payload = json.loads(
            raw_output,
            object_pairs_hook=_json_object_without_duplicates,
            parse_constant=_reject_json_constant,
        )
    except CaptureError:
        raise
    except json.JSONDecodeError as exc:
        raise CaptureError(f"the {service} vulnerability audit returned invalid JSON") from exc
    if not isinstance(payload, dict) or set(payload) != {"dependencies", "fixes"}:
        raise CaptureError(f"the {service} vulnerability audit schema changed")
    if payload["fixes"] != [] or not isinstance(payload["dependencies"], list):
        raise CaptureError(f"the {service} vulnerability audit result is invalid")

    audited: dict[str, str] = {}
    skipped_names: list[str] = []
    vulnerabilities: list[dict[str, object]] = []
    normalized_dependencies: list[dict[str, object]] = []
    for dependency in payload["dependencies"]:
        if not isinstance(dependency, dict):
            raise CaptureError(f"the {service} audit contains an invalid dependency")
        if set(dependency) == {"name", "skip_reason"}:
            skipped_names.append(_canonicalize_name(dependency["name"]))
            continue
        if set(dependency) != {"name", "version", "vulns"}:
            raise CaptureError(f"the {service} audit dependency schema changed")
        name = _canonicalize_name(dependency["name"])
        version = _validated_version(dependency["version"])
        if name in audited:
            raise CaptureError(f"the {service} audit contains a duplicate dependency")
        audited[name] = version
        vulns = dependency["vulns"]
        if not isinstance(vulns, list):
            raise CaptureError(f"the {service} audit vulnerability list is invalid")
        normalized_vulnerabilities: list[dict[str, object]] = []
        for vulnerability in vulns:
            if not isinstance(vulnerability, dict) or set(vulnerability) != {
                "id",
                "fix_versions",
                "aliases",
            }:
                raise CaptureError(f"the {service} audit vulnerability schema changed")
            aliases = vulnerability["aliases"]
            fixes = vulnerability["fix_versions"]
            if not isinstance(aliases, list) or not isinstance(fixes, list):
                raise CaptureError(f"the {service} audit vulnerability fields are invalid")
            normalized_vulnerability = {
                "aliases": sorted({_validated_identifier(alias) for alias in aliases}),
                "fix_versions": sorted({_validated_version(fix) for fix in fixes}),
                "id": _validated_identifier(vulnerability["id"]),
            }
            normalized_vulnerabilities.append(normalized_vulnerability)
            vulnerabilities.append(
                {
                    **normalized_vulnerability,
                    "package": name,
                    "version": version,
                }
            )
        normalized_dependencies.append(
            {
                "name": name,
                "version": version,
                "vulns": sorted(
                    normalized_vulnerabilities,
                    key=lambda item: str(item["id"]),
                ),
            }
        )

    if skipped_names:
        raise CaptureError(
            f"the {service} audit skipped packages: " + ",".join(sorted(set(skipped_names)))
        )
    _assert_exact_package_set(
        audited,
        installed,
        environment_label=f"the {service} audit report",
        lock_label="product environment",
    )
    if vulnerabilities:
        raise CaptureError(
            f"the {service} audit found {len(vulnerabilities)} known vulnerabilities"
        )
    summary = {
        "audited_package_count": len(audited),
        "known_vulnerability_count": 0,
        "service": service,
        "skipped_package_count": 0,
        "status": "pass",
        "vulnerabilities": [],
    }
    machine_readable_report = {
        "dependencies": sorted(
            normalized_dependencies,
            key=lambda item: (str(item["name"]), str(item["version"])),
        ),
        "fixes": [],
    }
    _assert_public_safe(machine_readable_report)
    return summary, machine_readable_report


def _audit_environment(
    audit_python: Path,
    site_paths: tuple[Path, ...],
    installed: dict[str, str],
) -> tuple[
    list[dict[str, object]],
    dict[str, dict[str, object]],
]:
    results: list[dict[str, object]] = []
    machine_readable_reports: dict[str, dict[str, object]] = {}
    audit_process_environment = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith("PIP_AUDIT_")
    }
    for service in AUDIT_SERVICES:
        with tempfile.TemporaryDirectory(prefix="shinari-pip-audit-cache-") as cache:
            command = [
                str(audit_python),
                "-I",
                "-m",
                "pip_audit",
                "--strict",
                "--format",
                "json",
                "--output",
                "-",
                "--desc",
                "off",
                "--aliases",
                "on",
                "--progress-spinner",
                "off",
                "--cache-dir",
                cache,
                "--osv-url",
                EXPECTED_OSV_URL,
                "--vulnerability-service",
                service,
            ]
            for package_path in site_paths:
                command.extend(("--path", str(package_path)))
            completed = _run_command(
                command,
                timeout=600,
                environment=audit_process_environment,
            )
        if completed.returncode not in {0, 1}:
            raise CaptureError(
                f"the {service} vulnerability audit could not complete "
                f"(exit_code={completed.returncode}, "
                f"JSON output={'present' if completed.stdout.strip() else 'empty'})"
            )
        if not completed.stdout.strip():
            raise CaptureError(
                f"the {service} vulnerability audit returned no JSON output "
                f"(exit_code={completed.returncode})"
            )
        summary, machine_readable_report = _parse_audit_payload(
            completed.stdout, service=service, installed=installed
        )
        if completed.returncode != 0:
            raise CaptureError(f"the {service} vulnerability audit failed")
        results.append(summary)
        machine_readable_reports[service] = machine_readable_report
    return (
        sorted(results, key=lambda item: str(item["service"])),
        machine_readable_reports,
    )


def _iter_json_strings(value: object):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _iter_json_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_json_strings(child)


def _iter_json_text_values(value: object, field: str = ""):
    if isinstance(value, str):
        yield field, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from _iter_json_text_values(child, key)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_json_text_values(child, field)


def _dynamic_private_markers() -> tuple[str, ...]:
    markers: list[str] = []
    for provider in (getpass.getuser, platform.node):
        try:
            value = provider().strip()
        except Exception:
            continue
        if len(value) >= 3:
            markers.append(value.casefold())
    return tuple(sorted(set(markers)))


def _assert_public_safe(report: dict[str, object]) -> None:
    private_markers = _dynamic_private_markers()
    for key in report:
        if not isinstance(key, str):
            raise CaptureError("the report contains a non-text key")
    for value in _iter_json_strings(report):
        folded = value.casefold()
        if (
            WINDOWS_ABSOLUTE_PATH_RE.search(value)
            or value.startswith(("/", "\\\\"))
            or UNIX_USER_PATH_RE.search(value)
            or "file://" in folded
        ):
            raise CaptureError("the report contains a machine-specific path")
        if any(ord(character) < 32 for character in value):
            raise CaptureError("the report contains control characters")

    # Compare names at identifier boundaries, not inside public words such as
    # "Windows" or "shinari". Fixed tool/platform identifiers are unambiguous
    # only in their designated metadata fields; free text receives no exemption.
    fixed_identifiers = {
        "name": {"pip", "pip-audit", "setuptools", "wheel"},
        "implementation": {"cpython"},
        "system": {"windows"},
        "machine": {"amd64", "x86_64"},
        "schema": {SCHEMA},
        "service": set(AUDIT_SERVICES),
    }
    for field, value in _iter_json_text_values(report):
        folded = value.casefold()
        if folded in fixed_identifiers.get(field, set()):
            continue
        if any(re.search(r"(?<![\w])" + re.escape(marker) + r"(?![\w])", folded)
               for marker in private_markers):
            raise CaptureError(
                "the report contains a current user or host identifier in a text value"
            )

    def scan_keys(value: object) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                tokens = {
                    token
                    for token in re.split(r"[^a-z0-9]+", key.casefold())
                    if token
                }
                if key != "environment_gate" and tokens & SENSITIVE_KEY_TOKENS:
                    raise CaptureError("the report schema contains a sensitive field")
                scan_keys(child)
        elif isinstance(value, list):
            for child in value:
                scan_keys(child)

    scan_keys(report)


def _package_rows(packages: dict[str, str]) -> list[dict[str, str]]:
    return [
        {"name": name, "version": packages[name]}
        for name in sorted(packages)
    ]


def build_report(
    *,
    source_commit_file: Path,
    public_manifest: Path,
    release_lock: Path,
    audit_lock: Path,
    audit_python: Path,
    captured_at_utc: str | None = None,
    audit_reports: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    timestamp = _normalized_timestamp(captured_at_utc)
    _assert_public_source_record_locations(
        source_commit_file,
        public_manifest,
        release_lock,
        audit_lock,
    )
    source_commit = _read_source_commit(source_commit_file)
    manifest = _load_and_verify_manifest(public_manifest, source_commit)
    locked, lock_hash = _load_release_lock(release_lock)
    audit_locked, audit_lock_hash = _load_audit_lock(audit_lock)
    python_info = _collect_python_info()
    windows_info = _collect_windows_info()
    site_paths = _product_site_paths()
    installed = _collect_installed_packages(site_paths)
    _assert_exact_package_set(installed, locked)
    packaging_tools = {
        tool: installed[tool] for tool in ("pip", "setuptools", "wheel")
    }
    pip_check = _run_pip_check()
    audit_interpreter = _validate_audit_python(audit_python)
    audit_installed = _collect_audit_installed_packages(audit_interpreter)
    _assert_exact_package_set(
        audit_installed,
        audit_locked,
        environment_label="audit environment",
        lock_label="audit lock",
    )
    audited_at_utc = _normalized_timestamp(None)
    audit_results, captured_audit_reports = _audit_environment(
        audit_interpreter, site_paths, installed
    )
    for result in audit_results:
        service = str(result["service"])
        result["machine_readable_report_sha256"] = _sha256_bytes(
            serialize_json_artifact(captured_audit_reports[service])
        )
    if audit_reports is not None:
        audit_reports.update(captured_audit_reports)

    report: dict[str, object] = {
        "captured_at_utc": timestamp,
        "environment_gate": "pass",
        "installed_package_count": len(installed),
        "installed_packages": _package_rows(installed),
        "operating_system": windows_info,
        "packaging_tools": packaging_tools,
        "pip_check": pip_check,
        "python": python_info,
        "schema": SCHEMA,
        "source": {
            "audit_lock_entry_count": len(audit_locked),
            "audit_lock_sha256": audit_lock_hash,
            "public_export_manifest_file_count": manifest["file_count"],
            "public_export_manifest_sha256": manifest["sha256"],
            "release_lock_entry_count": len(locked),
            "release_lock_sha256": lock_hash,
            "source_commit": source_commit,
        },
        "vulnerability_audit": {
            "audited_at_utc": audited_at_utc,
            "results": audit_results,
            "tool": {
                "name": "pip-audit",
                "version": audit_installed["pip-audit"],
            },
        },
    }
    _assert_public_safe(report)
    return report


def serialize_report(report: dict[str, object]) -> bytes:
    return serialize_json_artifact(report)


def serialize_json_artifact(payload: dict[str, object]) -> bytes:
    _assert_public_safe(payload)
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def _validate_output_destination(output: Path, public_manifest: Path) -> None:
    try:
        source_root = public_manifest.parent.resolve(strict=True)
    except OSError as exc:
        raise CaptureError("the public manifest parent is unavailable") from exc
    try:
        resolved_output = output.resolve(strict=False)
        parent = resolved_output.parent.resolve(strict=True)
    except OSError as exc:
        raise CaptureError("the sidecar output parent is unavailable") from exc
    if not parent.is_dir():
        raise CaptureError("the sidecar output parent is not a directory")
    if resolved_output == source_root or resolved_output.is_relative_to(source_root):
        raise CaptureError("the environment report must remain outside the public source tree")
    if _path_lexists(output):
        raise CaptureError("the environment report output already exists")


def _audit_output_paths(output: Path) -> dict[str, Path]:
    return {
        service: output.with_name(f"{output.stem}.pip-audit-{service}.json")
        for service in AUDIT_SERVICES
    }


def _validate_output_set(output: Path, public_manifest: Path) -> dict[str, Path]:
    audit_outputs = _audit_output_paths(output)
    outputs = [output, *audit_outputs.values()]
    try:
        resolved = [path.resolve(strict=False) for path in outputs]
    except OSError as exc:
        raise CaptureError("a release-evidence output is invalid") from exc
    if len({os.path.normcase(str(path)) for path in resolved}) != len(outputs):
        raise CaptureError("the release-evidence output names overlap")
    for path in outputs:
        _validate_output_destination(path, public_manifest)
    return audit_outputs


def _write_payloads_atomic(payloads: dict[Path, bytes]) -> None:
    if not payloads:
        raise CaptureError("no release-evidence payload was supplied")
    if any(_path_lexists(path) for path in payloads):
        raise CaptureError("a release-evidence output already exists")

    temporary_names: dict[Path, str] = {}
    completed_outputs: list[Path] = []
    try:
        for output, payload in payloads.items():
            descriptor = -1
            try:
                descriptor, temporary_name = tempfile.mkstemp(
                    dir=output.parent,
                    prefix=f".{output.name}.",
                    suffix=".tmp",
                )
                temporary_names[output] = temporary_name
                with os.fdopen(descriptor, "wb") as handle:
                    descriptor = -1
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
            finally:
                if descriptor >= 0:
                    try:
                        os.close(descriptor)
                    except OSError:
                        pass

        if any(_path_lexists(path) for path in payloads):
            raise CaptureError("a release-evidence output appeared during capture")

        # Publish the summary last: its presence then means both detailed audit
        # reports were already finalized.  A hard link is an atomic create that
        # cannot replace a path which appears after the preflight checks.
        summary_output = next(iter(payloads))
        publish_order = [
            *[path for path in payloads if path != summary_output],
            summary_output,
        ]
        for output in publish_order:
            temporary_name = temporary_names[output]
            os.link(temporary_name, output)
            completed_outputs.append(output)
            Path(temporary_name).unlink()
            temporary_names.pop(output)
    except CaptureError:
        raise
    except OSError as exc:
        raise CaptureError("the release-evidence outputs could not be written") from exc
    finally:
        if temporary_names or len(completed_outputs) != len(payloads):
            for output in completed_outputs:
                try:
                    output.unlink(missing_ok=True)
                except OSError:
                    pass
        for temporary_name in temporary_names.values():
            try:
                Path(temporary_name).unlink(missing_ok=True)
            except OSError:
                pass


def write_report_atomic(report: dict[str, object], output: Path) -> None:
    _write_payloads_atomic({output: serialize_report(report)})


def write_release_evidence_atomic(
    report: dict[str, object],
    audit_reports: dict[str, dict[str, object]],
    output: Path,
    audit_outputs: dict[str, Path],
) -> None:
    if set(audit_reports) != set(AUDIT_SERVICES) or set(audit_outputs) != set(
        AUDIT_SERVICES
    ):
        raise CaptureError("both vulnerability audit reports are required")
    payloads = {output: serialize_report(report)}
    for service in AUDIT_SERVICES:
        payloads[audit_outputs[service]] = serialize_json_artifact(
            audit_reports[service]
        )
    _write_payloads_atomic(payloads)


def capture_release_environment(
    *,
    source_commit_file: Path,
    public_manifest: Path,
    release_lock: Path,
    audit_lock: Path,
    audit_python: Path,
    output: Path,
    captured_at_utc: str | None = None,
) -> dict[str, object]:
    audit_outputs = _validate_output_set(output, public_manifest)
    audit_reports: dict[str, dict[str, object]] = {}
    report = build_report(
        source_commit_file=source_commit_file,
        public_manifest=public_manifest,
        release_lock=release_lock,
        audit_lock=audit_lock,
        audit_python=audit_python,
        captured_at_utc=captured_at_utc,
        audit_reports=audit_reports,
    )
    write_release_evidence_atomic(report, audit_reports, output, audit_outputs)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit-file", type=Path, required=True, help="SOURCE_COMMIT file in the exported public source tree")
    parser.add_argument("--public-manifest", type=Path, required=True, help="PUBLIC_EXPORT_MANIFEST.json for that same source tree")
    parser.add_argument("--release-lock", type=Path, required=True, help="Pinned CPU environment requirements for the exported release")
    parser.add_argument("--audit-lock", type=Path, required=True, help="Pinned packages installed in the separate audit environment")
    parser.add_argument("--audit-python", type=Path, required=True, help="Python executable in the separate pip-audit environment")
    parser.add_argument("--output", type=Path, required=True, help="New report path outside the public source tree; its parent must exist")
    parser.add_argument(
        "--captured-at-utc",
        default=None,
        help="Override the environment capture timestamp only; vulnerability queries retain their actual start time",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        capture_release_environment(
            source_commit_file=args.source_commit_file,
            public_manifest=args.public_manifest,
            release_lock=args.release_lock,
            audit_lock=args.audit_lock,
            audit_python=args.audit_python,
            output=args.output,
            captured_at_utc=args.captured_at_utc,
        )
    except CaptureError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception:
        print("ERROR: unexpected release-environment capture failure", file=sys.stderr)
        return 1
    print("Release environment sidecar and two audit reports created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
