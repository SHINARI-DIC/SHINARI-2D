#!/usr/bin/env python3
"""Check local iDICs Challenge inputs against the supplied source catalog.

Reads ZIP archives and standalone truth files without downloading data or
extracting files to disk. The catalog records identities for 25 image archives
and four Challenge 1 truth sources.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import stat
import sys
import zipfile
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
import tifffile


CATALOG_SCHEMA = "shinari/idics-official-source-catalog/3"
REPORT_SCHEMA = "shinari/idics-official-asset-verification/2"
EXPECTED_SET_COUNT = 25
EXPECTED_CHALLENGE_COUNTS = {"1.0": 19, "2.0": 6}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
TIFF_SUFFIXES = (".tif", ".tiff")
EXPECTED_AUXILIARY_TRUTH_LAYOUT = {
    "challenge1_set_descriptions": {
        "storage": "standalone_file",
        "relative_path": "challenge_1/2D Challenge 1.0 set descriptions.xlsx",
    },
    "challenge1_sample14_commanded": {
        "storage": "zip_member",
        "source_archive_relative_path": (
            "challenge_1/2D-DIC-Challenge-Matlab-Analysis.zip"
        ),
        "member_path": "Sample14/Sample14Commanded.mat",
    },
    "challenge1_sample15_commanded_line_cut": {
        "storage": "zip_member",
        "source_archive_relative_path": "challenge_1/Sample15.zip",
        "member_path": "CommandedDisplacementLineCut.xlsx",
    },
    "challenge1_sample16_stage_positions": {
        "storage": "zip_member",
        "source_archive_relative_path": "challenge_1/Sample16.zip",
        "member_path": "Sample16/Stage position information.xlsx",
    },
}


class CatalogError(ValueError):
    """Raised when the catalog itself is missing or invalid."""


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def pixel_sha256(array: np.ndarray) -> str:
    """Hash decoded pixels in C order; shape and dtype are checked separately."""

    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.tobytes(order="C")).hexdigest()


def _unsafe_member_reason(name: str) -> str | None:
    """Return a violation of the checked POSIX/Windows member-path restrictions."""

    if not name:
        return "empty member name"
    if "\x00" in name:
        return "NUL byte in member name"
    if name.startswith(("/", "\\")):
        return "absolute member path"
    if "\\" in name:
        return "backslash path separator"

    posix = PurePosixPath(name)
    windows = PureWindowsPath(name)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        return "absolute or drive-qualified member path"

    # Check the original components rather than PurePath's normalized result.
    components = re.split(r"[/\\]+", name.rstrip("/\\"))
    if any(component in {"", ".", ".."} for component in components):
        return "empty, current-directory, or parent-directory component"
    if any(":" in component for component in components):
        return "colon in member path component"
    return None


def _unsafe_relative_path_reason(name: str) -> str | None:
    reason = _unsafe_member_reason(name)
    if reason:
        return reason
    if name.endswith(("/", "\\")):
        return "archive path identifies a directory"
    return None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CatalogError(message)


def load_catalog(path: Path) -> dict[str, Any]:
    try:
        catalog = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CatalogError(f"catalog not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise CatalogError(f"catalog is not valid JSON: {exc}") from exc

    _require(isinstance(catalog, dict), "catalog root must be an object")
    _require(catalog.get("schema") == CATALOG_SCHEMA, "unexpected catalog schema")
    _require(
        catalog.get("expected_set_count") == EXPECTED_SET_COUNT,
        f"expected_set_count must be {EXPECTED_SET_COUNT}",
    )
    _require(
        catalog.get("expected_challenge_counts") == EXPECTED_CHALLENGE_COUNTS,
        f"expected_challenge_counts must be {EXPECTED_CHALLENGE_COUNTS}",
    )

    assets = catalog.get("assets")
    _require(isinstance(assets, list), "assets must be an array")
    _require(
        len(assets) == EXPECTED_SET_COUNT,
        f"catalog must contain exactly {EXPECTED_SET_COUNT} assets",
    )

    set_ids: set[str] = set()
    archive_paths: set[str] = set()
    challenge_counts: Counter[str] = Counter()
    for index, asset in enumerate(assets):
        label = f"assets[{index}]"
        _require(isinstance(asset, dict), f"{label} must be an object")
        set_id = asset.get("set_id")
        challenge = asset.get("challenge")
        relative_path = asset.get("relative_archive_path")
        archive_name = asset.get("archive_name")
        drive_id = asset.get("official_drive_file_id")
        download_url = asset.get("official_download_url")
        archive_bytes = asset.get("archive_bytes")
        archive_sha = asset.get("archive_sha256")
        members = asset.get("members")

        _require(isinstance(set_id, str) and set_id, f"{label}.set_id is required")
        _require(set_id not in set_ids, f"duplicate set_id: {set_id}")
        set_ids.add(set_id)
        _require(challenge in EXPECTED_CHALLENGE_COUNTS, f"{set_id}: invalid challenge")
        challenge_counts[challenge] += 1
        _require(
            isinstance(relative_path, str) and relative_path,
            f"{set_id}: relative_archive_path is required",
        )
        _require(
            _unsafe_relative_path_reason(relative_path) is None,
            f"{set_id}: unsafe relative_archive_path",
        )
        _require(relative_path not in archive_paths, f"duplicate archive path: {relative_path}")
        archive_paths.add(relative_path)
        _require(
            isinstance(archive_name, str) and archive_name == PurePosixPath(relative_path).name,
            f"{set_id}: archive_name does not match relative_archive_path",
        )
        _require(isinstance(drive_id, str) and drive_id, f"{set_id}: Drive file ID is required")
        _require(
            download_url == f"https://drive.google.com/uc?id={drive_id}",
            f"{set_id}: download URL and Drive file ID disagree",
        )
        _require(
            isinstance(archive_bytes, int) and archive_bytes > 0,
            f"{set_id}: archive_bytes must be positive",
        )
        _require(
            isinstance(archive_sha, str) and SHA256_RE.fullmatch(archive_sha) is not None,
            f"{set_id}: archive_sha256 must be lowercase SHA-256",
        )
        _require(isinstance(members, list) and members, f"{set_id}: members must not be empty")
        _require(asset.get("member_count") == len(members), f"{set_id}: member_count mismatch")

        member_names: set[str] = set()
        tiff_count = 0
        for member_index, member in enumerate(members):
            member_label = f"{set_id}.members[{member_index}]"
            _require(isinstance(member, dict), f"{member_label} must be an object")
            member_path = member.get("path")
            kind = member.get("kind")
            _require(isinstance(member_path, str), f"{member_label}.path is required")
            _require(
                _unsafe_member_reason(member_path) is None,
                f"{member_label}: unsafe member path",
            )
            _require(member_path not in member_names, f"{set_id}: duplicate catalog member")
            member_names.add(member_path)
            _require(kind in {"directory", "other", "tiff"}, f"{member_label}: invalid kind")
            if kind == "directory":
                _require(member_path.endswith("/"), f"{member_label}: directory must end with /")
            elif kind == "tiff":
                tiff_count += 1
                _require(member_path.lower().endswith(TIFF_SUFFIXES), f"{member_label}: not TIFF")
                shape = member.get("shape")
                dtype = member.get("dtype")
                digest = member.get("pixel_sha256")
                _require(
                    isinstance(shape, list)
                    and shape
                    and all(isinstance(value, int) and value > 0 for value in shape),
                    f"{member_label}: invalid decoded shape",
                )
                _require(isinstance(dtype, str) and dtype, f"{member_label}: dtype is required")
                _require(
                    isinstance(digest, str) and SHA256_RE.fullmatch(digest) is not None,
                    f"{member_label}: invalid pixel_sha256",
                )
        _require(asset.get("tiff_count") == tiff_count, f"{set_id}: tiff_count mismatch")

    _require(
        dict(challenge_counts) == EXPECTED_CHALLENGE_COUNTS,
        f"catalog challenge counts are {dict(challenge_counts)}, expected {EXPECTED_CHALLENGE_COUNTS}",
    )
    auxiliary = catalog.get("auxiliary_truth_assets")
    _require(isinstance(auxiliary, list), "auxiliary_truth_assets must be an array")
    _require(
        len(auxiliary) == len(EXPECTED_AUXILIARY_TRUTH_LAYOUT),
        "auxiliary_truth_assets must contain every frozen Challenge 1 truth source",
    )
    auxiliary_by_id: dict[str, dict[str, Any]] = {}
    archive_assets = {
        str(asset["relative_archive_path"]): asset for asset in assets
    }
    for index, truth_asset in enumerate(auxiliary):
        label = f"auxiliary_truth_assets[{index}]"
        _require(isinstance(truth_asset, dict), f"{label} must be an object")
        asset_id = truth_asset.get("asset_id")
        _require(isinstance(asset_id, str) and asset_id, f"{label}.asset_id is required")
        _require(asset_id not in auxiliary_by_id, f"duplicate auxiliary truth asset: {asset_id}")
        auxiliary_by_id[asset_id] = truth_asset
    _require(
        set(auxiliary_by_id) == set(EXPECTED_AUXILIARY_TRUTH_LAYOUT),
        "auxiliary truth asset identifiers differ from the frozen contract",
    )
    for asset_id, expected_layout in EXPECTED_AUXILIARY_TRUTH_LAYOUT.items():
        truth_asset = auxiliary_by_id[asset_id]
        _require(
            isinstance(truth_asset.get("purpose"), str) and truth_asset["purpose"],
            f"{asset_id}: purpose is required",
        )
        for key, expected_value in expected_layout.items():
            _require(
                truth_asset.get(key) == expected_value,
                f"{asset_id}: {key} differs from the frozen official layout",
            )
        drive_id = truth_asset.get("official_drive_file_id")
        download_url = truth_asset.get("official_download_url")
        _require(
            isinstance(drive_id, str) and drive_id,
            f"{asset_id}: Drive file ID is required",
        )
        _require(
            download_url == f"https://drive.google.com/uc?id={drive_id}",
            f"{asset_id}: download URL and Drive file ID disagree",
        )
        storage = truth_asset["storage"]
        if storage == "standalone_file":
            relative_path = truth_asset.get("relative_path")
            _require(
                isinstance(relative_path, str)
                and _unsafe_relative_path_reason(relative_path) is None,
                f"{asset_id}: unsafe standalone relative path",
            )
            _require(
                isinstance(truth_asset.get("bytes"), int) and truth_asset["bytes"] > 0,
                f"{asset_id}: bytes must be positive",
            )
            _require(
                isinstance(truth_asset.get("sha256"), str)
                and SHA256_RE.fullmatch(truth_asset["sha256"]) is not None,
                f"{asset_id}: sha256 must be lowercase SHA-256",
            )
        else:
            source_path = truth_asset.get("source_archive_relative_path")
            member_path = truth_asset.get("member_path")
            _require(
                isinstance(source_path, str)
                and _unsafe_relative_path_reason(source_path) is None,
                f"{asset_id}: unsafe source archive path",
            )
            _require(
                isinstance(member_path, str) and _unsafe_member_reason(member_path) is None,
                f"{asset_id}: unsafe source member path",
            )
            for byte_key in ("source_archive_bytes", "member_bytes"):
                _require(
                    isinstance(truth_asset.get(byte_key), int)
                    and truth_asset[byte_key] > 0,
                    f"{asset_id}: {byte_key} must be positive",
                )
            for hash_key in ("source_archive_sha256", "member_sha256"):
                _require(
                    isinstance(truth_asset.get(hash_key), str)
                    and SHA256_RE.fullmatch(truth_asset[hash_key]) is not None,
                    f"{asset_id}: {hash_key} must be lowercase SHA-256",
                )
            catalog_archive = archive_assets.get(str(source_path))
            if catalog_archive is not None:
                _require(
                    int(catalog_archive["archive_bytes"])
                    == int(truth_asset["source_archive_bytes"])
                    and str(catalog_archive["archive_sha256"])
                    == str(truth_asset["source_archive_sha256"]),
                    f"{asset_id}: source archive identity differs from the set archive contract",
                )
                _require(
                    catalog_archive["official_drive_file_id"] == drive_id
                    and catalog_archive["official_download_url"] == download_url,
                    f"{asset_id}: source archive provenance differs from the set archive contract",
                )
    return catalog


def _resolved_archive_path(root: Path, relative_path: str) -> Path:
    resolved_root = root.resolve()
    archive = (resolved_root / Path(*PurePosixPath(relative_path).parts)).resolve()
    try:
        archive.relative_to(resolved_root)
    except ValueError as exc:
        raise CatalogError(f"archive path escapes verification root: {relative_path}") from exc
    return archive


def _zip_security_errors(infos: list[zipfile.ZipInfo]) -> list[str]:
    errors: list[str] = []
    names = [info.filename for info in infos]
    duplicate_names = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicate_names:
        errors.append(f"duplicate ZIP member names: {duplicate_names}")

    folded: dict[str, str] = {}
    collisions: list[tuple[str, str]] = []
    for name in names:
        key = name.casefold()
        prior = folded.get(key)
        if prior is not None and prior != name:
            collisions.append((prior, name))
        else:
            folded[key] = name
    if collisions:
        errors.append(f"case-insensitive ZIP path collisions: {collisions}")

    for info in infos:
        if reason := _unsafe_member_reason(info.filename):
            errors.append(f"unsafe ZIP member {info.filename!r}: {reason}")
        if info.flag_bits & 0x1:
            errors.append(f"encrypted ZIP member is not allowed: {info.filename!r}")
        unix_mode = (info.external_attr >> 16) & 0xFFFF
        if unix_mode and stat.S_ISLNK(unix_mode):
            errors.append(f"symbolic-link ZIP member is not allowed: {info.filename!r}")
    return errors


def _verify_one(root: Path, asset: dict[str, Any]) -> dict[str, Any]:
    set_id = asset["set_id"]
    relative_path = asset["relative_archive_path"]
    archive = _resolved_archive_path(root, relative_path)
    result: dict[str, Any] = {
        "set_id": set_id,
        "challenge": asset["challenge"],
        "relative_archive_path": relative_path,
        "status": "invalid",
        "errors": [],
    }
    errors: list[str] = result["errors"]

    if not archive.exists():
        result["status"] = "missing"
        errors.append("expected archive is missing")
        return result
    if not archive.is_file():
        errors.append("expected archive path is not a regular file")
        return result

    try:
        observed_bytes = archive.stat().st_size
        result["archive_bytes"] = observed_bytes
        if observed_bytes != asset["archive_bytes"]:
            errors.append(
                f"archive byte count mismatch: observed {observed_bytes}, expected {asset['archive_bytes']}"
            )
        observed_sha = sha256_file(archive)
        result["archive_sha256"] = observed_sha
        if observed_sha != asset["archive_sha256"]:
            errors.append("archive SHA-256 mismatch")

        # Do not decompress data whose outer identity is not exactly catalogued.
        if errors:
            return result

        with zipfile.ZipFile(archive, "r") as zipped:
            infos = zipped.infolist()
            errors.extend(_zip_security_errors(infos))

            observed_names = [info.filename for info in infos]
            expected_names = [member["path"] for member in asset["members"]]
            missing_members = sorted(set(expected_names) - set(observed_names))
            extra_members = sorted(set(observed_names) - set(expected_names))
            if missing_members:
                errors.append(f"missing ZIP members: {missing_members}")
            if extra_members:
                errors.append(f"unexpected ZIP members: {extra_members}")
            if len(observed_names) != len(expected_names):
                errors.append(
                    "ZIP member count mismatch: "
                    f"observed {len(observed_names)}, expected {len(expected_names)}"
                )

            bad_crc_member = zipped.testzip()
            if bad_crc_member is not None:
                errors.append(f"ZIP CRC check failed: {bad_crc_member!r}")

            info_by_name = {info.filename: info for info in infos}
            if not errors:
                for member in asset["members"]:
                    if member["kind"] != "tiff":
                        continue
                    info = info_by_name[member["path"]]
                    with zipped.open(info, "r") as stream:
                        payload = stream.read()
                    try:
                        array = tifffile.imread(io.BytesIO(payload))
                    except Exception as exc:  # pragma: no cover - exact codec error is environment-specific
                        errors.append(f"TIFF decode failed for {info.filename!r}: {exc}")
                        continue
                    observed_shape = list(array.shape)
                    observed_dtype = str(array.dtype)
                    observed_pixel_sha = pixel_sha256(array)
                    if observed_shape != member["shape"]:
                        errors.append(
                            f"TIFF shape mismatch for {info.filename!r}: "
                            f"observed {observed_shape}, expected {member['shape']}"
                        )
                    if observed_dtype != member["dtype"]:
                        errors.append(
                            f"TIFF dtype mismatch for {info.filename!r}: "
                            f"observed {observed_dtype}, expected {member['dtype']}"
                        )
                    if observed_pixel_sha != member["pixel_sha256"]:
                        errors.append(f"TIFF decoded-pixel SHA-256 mismatch for {info.filename!r}")
    except (OSError, zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as exc:
        errors.append(f"Archive inspection failed ({type(exc).__name__}): {exc}")

    if not errors:
        result["status"] = "valid"
    return result


def load_verified_auxiliary_truth_bytes(
    root: Path,
    catalog: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Check truth-source file identities and return catalog-matching payloads."""

    root = root.resolve()
    results: list[dict[str, Any]] = []
    payloads: dict[str, bytes] = {}
    for asset in catalog["auxiliary_truth_assets"]:
        asset_id = str(asset["asset_id"])
        storage = str(asset["storage"])
        result: dict[str, Any] = {
            "asset_id": asset_id,
            "storage": storage,
            "status": "invalid",
            "errors": [],
        }
        errors: list[str] = result["errors"]
        if storage == "standalone_file":
            relative_path = str(asset["relative_path"])
            result["relative_path"] = relative_path
            path = _resolved_archive_path(root, relative_path)
            if not path.exists():
                result["status"] = "missing"
                errors.append("expected standalone truth file is missing")
                results.append(result)
                continue
            if not path.is_file():
                errors.append("standalone truth path is not a regular file")
                results.append(result)
                continue
            payload = path.read_bytes()
            observed_bytes = len(payload)
            observed_sha = hashlib.sha256(payload).hexdigest()
            result.update(
                expected_bytes=int(asset["bytes"]),
                observed_bytes=observed_bytes,
                expected_sha256=str(asset["sha256"]),
                observed_sha256=observed_sha,
            )
            if observed_bytes != int(asset["bytes"]):
                errors.append("standalone truth byte count mismatch")
            if observed_sha != str(asset["sha256"]):
                errors.append("standalone truth SHA-256 mismatch")
            if not errors:
                payloads[asset_id] = payload
        else:
            relative_path = str(asset["source_archive_relative_path"])
            member_path = str(asset["member_path"])
            result.update(
                source_archive_relative_path=relative_path,
                member_path=member_path,
            )
            archive = _resolved_archive_path(root, relative_path)
            if not archive.exists():
                result["status"] = "missing"
                errors.append("expected truth source archive is missing")
                results.append(result)
                continue
            if not archive.is_file():
                errors.append("truth source archive path is not a regular file")
                results.append(result)
                continue
            archive_payload = archive.read_bytes()
            observed_archive_bytes = len(archive_payload)
            observed_archive_sha = hashlib.sha256(archive_payload).hexdigest()
            result.update(
                expected_source_archive_bytes=int(asset["source_archive_bytes"]),
                observed_source_archive_bytes=observed_archive_bytes,
                expected_source_archive_sha256=str(asset["source_archive_sha256"]),
                observed_source_archive_sha256=observed_archive_sha,
                expected_member_bytes=int(asset["member_bytes"]),
                expected_member_sha256=str(asset["member_sha256"]),
            )
            if observed_archive_bytes != int(asset["source_archive_bytes"]):
                errors.append("truth source archive byte count mismatch")
            if observed_archive_sha != str(asset["source_archive_sha256"]):
                errors.append("truth source archive SHA-256 mismatch")
            # Never decompress bytes from an archive whose outer identity is wrong.
            if not errors:
                try:
                    with zipfile.ZipFile(io.BytesIO(archive_payload), "r") as zipped:
                        infos = zipped.infolist()
                        errors.extend(_zip_security_errors(infos))
                        matching = [info for info in infos if info.filename == member_path]
                        if len(matching) != 1:
                            errors.append(
                                "truth ZIP member is missing or duplicated: "
                                f"{member_path!r}"
                            )
                            payload = None
                        else:
                            payload = zipped.read(matching[0])
                    if payload is not None:
                        observed_member_sha = hashlib.sha256(payload).hexdigest()
                        result.update(
                            observed_member_bytes=len(payload),
                            observed_member_sha256=observed_member_sha,
                        )
                        if len(payload) != int(asset["member_bytes"]):
                            errors.append("truth ZIP member byte count mismatch")
                        if observed_member_sha != str(asset["member_sha256"]):
                            errors.append("truth ZIP member SHA-256 mismatch")
                        if not errors:
                            payloads[asset_id] = payload
                except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
                    errors.append(f"truth ZIP inspection failed: {exc}")
        if not errors:
            result["status"] = "valid"
        results.append(result)

    status_counts = Counter(result["status"] for result in results)
    report = {
        "planned_truth_assets": len(EXPECTED_AUXILIARY_TRUTH_LAYOUT),
        "valid_truth_assets": status_counts.get("valid", 0),
        "missing_truth_assets": status_counts.get("missing", 0),
        "invalid_truth_assets": status_counts.get("invalid", 0),
        "complete": status_counts.get("valid", 0)
        == len(EXPECTED_AUXILIARY_TRUTH_LAYOUT),
        "assets": results,
    }
    if not report["complete"]:
        payloads.clear()
    return report, payloads


def verify_auxiliary_truth_assets(
    root: Path,
    catalog: dict[str, Any],
) -> dict[str, Any]:
    report, _ = load_verified_auxiliary_truth_bytes(root, catalog)
    return report


def verify_assets(root: Path, catalog_path: Path) -> dict[str, Any]:
    catalog = load_catalog(catalog_path)
    root = root.resolve()
    asset_results = [_verify_one(root, asset) for asset in catalog["assets"]]
    truth_report = verify_auxiliary_truth_assets(root, catalog)
    status_counts = Counter(result["status"] for result in asset_results)
    observed_challenge_counts: dict[str, dict[str, int]] = {}
    for challenge in EXPECTED_CHALLENGE_COUNTS:
        subset = [result for result in asset_results if result["challenge"] == challenge]
        observed_challenge_counts[challenge] = {
            "planned": len(subset),
            "present": sum(result["status"] != "missing" for result in subset),
            "valid": sum(result["status"] == "valid" for result in subset),
        }

    report = {
        "schema": REPORT_SCHEMA,
        "verification_root": str(root),
        "catalog": str(catalog_path.resolve()),
        "planned_sets": EXPECTED_SET_COUNT,
        "present_sets": EXPECTED_SET_COUNT - status_counts.get("missing", 0),
        "valid_sets": status_counts.get("valid", 0),
        "missing_sets": status_counts.get("missing", 0),
        "invalid_sets": status_counts.get("invalid", 0),
        "challenge_counts": observed_challenge_counts,
        "truth_assets": truth_report,
        "complete": (
            status_counts.get("valid", 0) == EXPECTED_SET_COUNT
            and truth_report["complete"] is True
        ),
        "assets": asset_results,
    }
    return report


def _print_text_report(report: dict[str, Any]) -> None:
    print(
        "iDICs official asset verification: "
        f"valid {report['valid_sets']}/{report['planned_sets']}, "
        f"missing {report['missing_sets']}, invalid {report['invalid_sets']}"
    )
    for challenge, counts in report["challenge_counts"].items():
        print(
            f"  Challenge {challenge}: valid {counts['valid']}/{counts['planned']}, "
            f"present {counts['present']}/{counts['planned']}"
        )
    for asset in report["assets"]:
        if asset["status"] == "valid":
            continue
        print(f"  [{asset['status'].upper()}] {asset['set_id']}: {asset['relative_archive_path']}")
        for error in asset["errors"]:
            print(f"    - {error}")
    truth = report["truth_assets"]
    print(
        "  Challenge 1 truth assets: "
        f"valid {truth['valid_truth_assets']}/{truth['planned_truth_assets']}"
    )
    for asset in truth["assets"]:
        if asset["status"] == "valid":
            continue
        print(f"  [{asset['status'].upper()}] {asset['asset_id']}")
        for error in asset["errors"]:
            print(f"    - {error}")
    print("PASS" if report["complete"] else "FAIL")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Check local files for the 25 iDICs Challenge image archives and four "
            "Challenge 1 truth sources against the source catalog, without extracting "
            "files to disk."
        )
    )
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="Root containing challenge_1/ and challenge_2/ archive directories.",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path(__file__).with_name("source_catalog.json"),
        help="Source catalog (defaults to source_catalog.json beside this script).",
    )
    parser.add_argument("--json", action="store_true", help="Print the full machine-readable report.")
    args = parser.parse_args(argv)

    try:
        report = verify_assets(args.root, args.catalog)
    except CatalogError as exc:
        if args.json:
            print(json.dumps({"schema": REPORT_SCHEMA, "complete": False, "catalog_error": str(exc)}))
        else:
            print(f"CATALOG ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_text_report(report)
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
