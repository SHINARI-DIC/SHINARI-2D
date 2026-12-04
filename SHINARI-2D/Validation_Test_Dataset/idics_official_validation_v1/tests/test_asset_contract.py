"""Test catalog identifiers and asset checks with synthetic files.

The bundled-catalog test pins recorded source identifiers without querying
the official server. Other tests use small TIFFs and placeholder truth bytes
to check file identity, missing assets, and ZIP contents; they do not validate
the scientific contents of official truth files or DIC accuracy.
"""

from __future__ import annotations

import io
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import tifffile


SUITE_DIR = Path(__file__).resolve().parents[1]
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from verify_assets import (  # noqa: E402
    CATALOG_SCHEMA,
    CatalogError,
    EXPECTED_CHALLENGE_COUNTS,
    EXPECTED_SET_COUNT,
    pixel_sha256,
    sha256_file,
    verify_assets,
)


def test_bundled_catalog_keeps_the_reviewed_official_source_listing() -> None:
    """Pin catalog counts, source URLs, and file identifiers without a server query."""

    catalog = json.loads((SUITE_DIR / "source_catalog.json").read_text(encoding="utf-8"))
    assert catalog["schema"] == "shinari/idics-official-source-catalog/3"
    assert catalog["suite_id"] == "idics_official_validation_v1"
    assert catalog["expected_set_count"] == 25
    assert catalog["expected_challenge_counts"] == {"1.0": 19, "2.0": 6}
    assert catalog["official_sources"] == {
        "index_url": "https://idics.org/challenge/",
        "challenge_1_0": {
            "folder_id": "1tNUKPJ7UJOm23JhERtkrIy5gSBiwV3Dj",
            "folder_url": (
                "https://drive.google.com/drive/folders/"
                "1tNUKPJ7UJOm23JhERtkrIy5gSBiwV3Dj"
            ),
            "listing_evidence_sha256": (
                "de951d70664ded8737cc1470fbdde6c01dfb5f7aba15fb6af108845db94b2e2f"
            ),
        },
        "challenge_2_0": {
            "folder_id": "1ASWZZZjV1SPnjiFncb5ofOtfrrRfFhSw",
            "folder_url": (
                "https://drive.google.com/drive/folders/"
                "1ASWZZZjV1SPnjiFncb5ofOtfrrRfFhSw"
            ),
            "listing_evidence_sha256": (
                "5ccbf8c10b83b2b8cf697d34df49d149ae097c3e7248bdb92f50480fd4694ca0"
            ),
        },
    }
    observed_assets = [
        (
            item["set_id"],
            item["relative_archive_path"],
            item["official_drive_file_id"],
        )
        for item in catalog["assets"]
    ]
    assert observed_assets == [
        ("challenge_1_0_sample1", "challenge_1/Sample1.zip", "1UUL4-mzJhp0Ffl1E0e6gcbXdGSP_VXUh"),
        ("challenge_1_0_sample2", "challenge_1/Sample2.zip", "1Ri_VyujPXYgfNoiIBD13xfPrN09Eu0pz"),
        ("challenge_1_0_sample3", "challenge_1/Sample3.zip", "15KE1UcxWE7hs_SI-Bjwi0RbM6By6OkXf"),
        (
            "challenge_1_0_sample3b",
            "challenge_1/Sample3b.zip",
            "1JpQ7ZUZeFCCUNf-qW1-iz8L8JUOJKDnQ",
        ),
        ("challenge_1_0_sample4", "challenge_1/Sample4.zip", "1X3i6mjNqTPvtpdnoqLNsEbS5_u2K6d44"),
        ("challenge_1_0_sample5", "challenge_1/Sample5.zip", "1scWn-WSm2RdVW1Y2wNsXOgeDhLLMs7ax"),
        ("challenge_1_0_sample6", "challenge_1/Sample6.zip", "1dGME-Pu8hbzBJ5hpR8lowW2VElw3KHtt"),
        ("challenge_1_0_sample7", "challenge_1/Sample7.zip", "1bLYMspa8_kVf-992TCYo7zVakCSp5G9h"),
        ("challenge_1_0_sample8", "challenge_1/Sample8.zip", "1X4j6MipjF_6T_isbC9Di_xqo6qZpkr4p"),
        ("challenge_1_0_sample9", "challenge_1/Sample9.zip", "1T-c8SrJZntj9AsEqe9gfT8KnP7F9WgT6"),
        (
            "challenge_1_0_sample10",
            "challenge_1/Sample10.zip",
            "1o5HNEm_lHXsJy-VXk81mSuB9wptT4Fi1",
        ),
        (
            "challenge_1_0_sample11",
            "challenge_1/Sample11.zip",
            "1SsPUj04DCG0OsLPyFc0H-ba7OzBk_26G",
        ),
        (
            "challenge_1_0_sample11b",
            "challenge_1/Sample11b.zip",
            "16Sc4UEKXXF8qfoZh7fab6K2br2SJuqHZ",
        ),
        (
            "challenge_1_0_sample12",
            "challenge_1/Sample12.zip",
            "1pPXZusCx-1tyrv0Lrb0j3nc5KhbxKdvX",
        ),
        (
            "challenge_1_0_sample13",
            "challenge_1/Sample13.zip",
            "12p17AghFTckRKatgqUg-4kRKftT6MAJ2",
        ),
        (
            "challenge_1_0_sample14",
            "challenge_1/Sample14.zip",
            "13lG8piOhYXqMdvIFmmmRq9wzodoCAXhX",
        ),
        (
            "challenge_1_0_sample15",
            "challenge_1/Sample15.zip",
            "1atXVEI7cx6MlwXexrZn7MohbY_RP0mHF",
        ),
        (
            "challenge_1_0_sample16",
            "challenge_1/Sample16.zip",
            "1Sc0pPlU24UUBnOXx2esNp5U0gN2QPRP1",
        ),
        (
            "challenge_1_0_sample17",
            "challenge_1/Sample17.zip",
            "1LxtaISzNs7kKm-BpFu6kEmCm8es9Hyb-",
        ),
        (
            "challenge_2_0_star1nonoise",
            "challenge_2/Star1NoNoise.zip",
            "1j3ayDycVl9KqPC5NYORiZNjaDBHgi9Ku",
        ),
        (
            "challenge_2_0_star2noise",
            "challenge_2/Star2Noise.zip",
            "1hVY_Ix7gwjiBqoM_LYvzRzteEx0l7Diq",
        ),
        (
            "challenge_2_0_star3nonoisestrain",
            "challenge_2/Star3NoNoiseStrain.zip",
            "1EMYLMM--sWZtfO0_eSsak3eGGsU_NDze",
        ),
        (
            "challenge_2_0_star4noisestrain",
            "challenge_2/Star4NoiseStrain.zip",
            "1TCQuvD2D6yc9F6fSNE6852ykpNis48UU",
        ),
        (
            "challenge_2_0_star5largenoisy",
            "challenge_2/Star5LargeNoisy.zip",
            "1VzVywn8c24OCdjoVFrpYiswXbq6h32-l",
        ),
        (
            "challenge_2_0_star6strainnoisy",
            "challenge_2/Star6StrainNoisy.zip",
            "13LsUQpQ35yiamECvWCPBV4ItM-mM1P8u",
        ),
    ]
    assert [
        (item["asset_id"], item["official_drive_file_id"])
        for item in catalog["auxiliary_truth_assets"]
    ] == [
        ("challenge1_set_descriptions", "1vEFb6IbAhsq80PB0gbba3ozD6263aEv8"),
        ("challenge1_sample14_commanded", "1347IO2DzmFnTaBhpN-z3-AL4WiQVc4ot"),
        (
            "challenge1_sample15_commanded_line_cut",
            "1atXVEI7cx6MlwXexrZn7MohbY_RP0mHF",
        ),
        (
            "challenge1_sample16_stage_positions",
            "1Sc0pPlU24UUBnOXx2esNp5U0gN2QPRP1",
        ),
    ]


def _tiff_bytes(value: int) -> tuple[bytes, np.ndarray]:
    array = np.arange(12, dtype=np.uint8).reshape(3, 4) + np.uint8(value)
    stream = io.BytesIO()
    tifffile.imwrite(stream, array, photometric="minisblack", metadata=None)
    return stream.getvalue(), array


def _save_catalog(path: Path, catalog: dict) -> None:
    path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")


def _refresh_archive_identity(root: Path, asset: dict) -> None:
    archive = root / Path(*Path(asset["relative_archive_path"]).parts)
    asset["archive_bytes"] = archive.stat().st_size
    asset["archive_sha256"] = sha256_file(archive)


def _make_fake_suite(tmp_path: Path) -> tuple[Path, Path, dict]:
    """Create 25 synthetic archive slots and four placeholder truth assets."""

    root = tmp_path / "official_downloads"
    assets = []
    sample15_truth = b"fake Sample15 commanded line cut"
    sample16_truth = b"fake Sample16 stage positions"
    for index in range(EXPECTED_SET_COUNT):
        challenge = "1.0" if index < EXPECTED_CHALLENGE_COUNTS["1.0"] else "2.0"
        directory = "challenge_1" if challenge == "1.0" else "challenge_2"
        archive_name = (
            "Sample15.zip"
            if index == 14
            else "Sample16.zip" if index == 15 else f"FakeSet{index + 1:02d}.zip"
        )
        relative_archive_path = f"{directory}/{archive_name}"
        archive = root / directory / archive_name
        archive.parent.mkdir(parents=True, exist_ok=True)
        payload, pixels = _tiff_bytes(index)
        member_path = f"set_{index + 1:02d}/image.tif"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
            zipped.writestr(member_path, payload)
            if index == 14:
                zipped.writestr("CommandedDisplacementLineCut.xlsx", sample15_truth)
            elif index == 15:
                zipped.writestr(
                    "Sample16/Stage position information.xlsx", sample16_truth
                )

        drive_id = f"fake-drive-id-{index + 1:02d}"
        assets.append(
            {
                "set_id": f"fake_set_{index + 1:02d}",
                "challenge": challenge,
                "official_drive_file_id": drive_id,
                "official_download_url": f"https://drive.google.com/uc?id={drive_id}",
                "relative_archive_path": relative_archive_path,
                "archive_name": archive_name,
                "archive_bytes": archive.stat().st_size,
                "archive_sha256": sha256_file(archive),
                "member_count": 2 if index in {14, 15} else 1,
                "tiff_count": 1,
                "members": [
                    {
                        "path": member_path,
                        "kind": "tiff",
                        "shape": list(pixels.shape),
                        "dtype": str(pixels.dtype),
                        "pixel_sha256": pixel_sha256(pixels),
                    },
                    *(
                        [
                            {
                                "path": "CommandedDisplacementLineCut.xlsx",
                                "kind": "other",
                            }
                        ]
                        if index == 14
                        else [
                            {
                                "path": "Sample16/Stage position information.xlsx",
                                "kind": "other",
                            }
                        ]
                        if index == 15
                        else []
                    ),
                ],
            }
        )

    descriptions = root / "challenge_1" / "2D Challenge 1.0 set descriptions.xlsx"
    descriptions.write_bytes(b"fake Challenge 1 set descriptions")
    matlab_archive = (
        root / "challenge_1" / "2D-DIC-Challenge-Matlab-Analysis.zip"
    )
    sample14_truth = b"fake Sample14 commanded MAT"
    with zipfile.ZipFile(
        matlab_archive, "w", compression=zipfile.ZIP_DEFLATED
    ) as zipped:
        zipped.writestr("Sample14/Sample14Commanded.mat", sample14_truth)

    sample15_archive = root / "challenge_1" / "Sample15.zip"
    sample16_archive = root / "challenge_1" / "Sample16.zip"
    catalog = {
        "schema": CATALOG_SCHEMA,
        "suite_id": "fake_idics_asset_contract",
        "expected_set_count": EXPECTED_SET_COUNT,
        "expected_challenge_counts": EXPECTED_CHALLENGE_COUNTS,
        "auxiliary_truth_assets": [
            {
                "asset_id": "challenge1_set_descriptions",
                "purpose": "fake description truth",
                "storage": "standalone_file",
                "official_drive_file_id": "fake-description-drive-id",
                "official_download_url": (
                    "https://drive.google.com/uc?id=fake-description-drive-id"
                ),
                "relative_path": "challenge_1/2D Challenge 1.0 set descriptions.xlsx",
                "bytes": descriptions.stat().st_size,
                "sha256": sha256_file(descriptions),
            },
            {
                "asset_id": "challenge1_sample14_commanded",
                "purpose": "fake Sample14 truth",
                "storage": "zip_member",
                "official_drive_file_id": "fake-matlab-drive-id",
                "official_download_url": (
                    "https://drive.google.com/uc?id=fake-matlab-drive-id"
                ),
                "source_archive_relative_path": (
                    "challenge_1/2D-DIC-Challenge-Matlab-Analysis.zip"
                ),
                "source_archive_bytes": matlab_archive.stat().st_size,
                "source_archive_sha256": sha256_file(matlab_archive),
                "member_path": "Sample14/Sample14Commanded.mat",
                "member_bytes": len(sample14_truth),
                "member_sha256": hashlib.sha256(sample14_truth).hexdigest(),
            },
            {
                "asset_id": "challenge1_sample15_commanded_line_cut",
                "purpose": "fake Sample15 truth",
                "storage": "zip_member",
                "official_drive_file_id": "fake-drive-id-15",
                "official_download_url": (
                    "https://drive.google.com/uc?id=fake-drive-id-15"
                ),
                "source_archive_relative_path": "challenge_1/Sample15.zip",
                "source_archive_bytes": sample15_archive.stat().st_size,
                "source_archive_sha256": sha256_file(sample15_archive),
                "member_path": "CommandedDisplacementLineCut.xlsx",
                "member_bytes": len(sample15_truth),
                "member_sha256": hashlib.sha256(sample15_truth).hexdigest(),
            },
            {
                "asset_id": "challenge1_sample16_stage_positions",
                "purpose": "fake Sample16 truth",
                "storage": "zip_member",
                "official_drive_file_id": "fake-drive-id-16",
                "official_download_url": (
                    "https://drive.google.com/uc?id=fake-drive-id-16"
                ),
                "source_archive_relative_path": "challenge_1/Sample16.zip",
                "source_archive_bytes": sample16_archive.stat().st_size,
                "source_archive_sha256": sha256_file(sample16_archive),
                "member_path": "Sample16/Stage position information.xlsx",
                "member_bytes": len(sample16_truth),
                "member_sha256": hashlib.sha256(sample16_truth).hexdigest(),
            },
        ],
        "assets": assets,
    }
    catalog_path = tmp_path / "source_catalog.json"
    _save_catalog(catalog_path, catalog)
    return root, catalog_path, catalog


def test_all_25_official_set_slots_are_required_and_can_pass(tmp_path: Path) -> None:
    """A complete synthetic suite satisfies the 19-plus-6 asset count contract."""

    root, catalog_path, _ = _make_fake_suite(tmp_path)

    report = verify_assets(root, catalog_path)

    assert report["planned_sets"] == 25
    assert report["present_sets"] == 25
    assert report["valid_sets"] == 25
    assert report["missing_sets"] == 0
    assert report["invalid_sets"] == 0
    assert report["challenge_counts"]["1.0"] == {"planned": 19, "present": 19, "valid": 19}
    assert report["challenge_counts"]["2.0"] == {"planned": 6, "present": 6, "valid": 6}
    assert report["complete"] is True


def test_truth_member_outer_file_provenance_must_match_its_image_archive(
    tmp_path: Path,
) -> None:
    root, catalog_path, catalog = _make_fake_suite(tmp_path)
    truth = catalog["auxiliary_truth_assets"][2]
    truth["official_drive_file_id"] = "different-drive-file"
    truth["official_download_url"] = (
        "https://drive.google.com/uc?id=different-drive-file"
    )
    _save_catalog(catalog_path, catalog)

    with pytest.raises(CatalogError, match="provenance differs"):
        verify_assets(root, catalog_path)


def test_missing_archive_remains_in_denominator(tmp_path: Path) -> None:
    root, catalog_path, catalog = _make_fake_suite(tmp_path)
    missing_asset = catalog["assets"][7]
    missing_archive = root / Path(*Path(missing_asset["relative_archive_path"]).parts)
    missing_archive.unlink()

    report = verify_assets(root, catalog_path)

    assert report["planned_sets"] == 25
    assert report["present_sets"] == 24
    assert report["valid_sets"] == 24
    assert report["missing_sets"] == 1
    assert report["complete"] is False
    result = next(item for item in report["assets"] if item["set_id"] == missing_asset["set_id"])
    assert result["status"] == "missing"


def test_archive_byte_tampering_is_rejected(tmp_path: Path) -> None:
    root, catalog_path, catalog = _make_fake_suite(tmp_path)
    asset = catalog["assets"][0]
    archive = root / Path(*Path(asset["relative_archive_path"]).parts)
    with archive.open("ab") as stream:
        stream.write(b"tampered")

    report = verify_assets(root, catalog_path)

    result = report["assets"][0]
    assert result["status"] == "invalid"
    assert any("archive byte count mismatch" in error for error in result["errors"])
    assert any("archive SHA-256 mismatch" in error for error in result["errors"])
    assert report["valid_sets"] == 24
    assert report["complete"] is False


def test_unexpected_zip_member_is_rejected(tmp_path: Path) -> None:
    root, catalog_path, catalog = _make_fake_suite(tmp_path)
    asset = catalog["assets"][0]
    archive = root / Path(*Path(asset["relative_archive_path"]).parts)
    with zipfile.ZipFile(archive, "a", compression=zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr("unexpected.txt", b"not in the catalog")
    _refresh_archive_identity(root, asset)
    _save_catalog(catalog_path, catalog)

    report = verify_assets(root, catalog_path)

    result = report["assets"][0]
    assert result["status"] == "invalid"
    assert any("unexpected ZIP members" in error for error in result["errors"])
    assert report["complete"] is False


def test_zip_slip_member_is_rejected_without_extraction(tmp_path: Path) -> None:
    root, catalog_path, catalog = _make_fake_suite(tmp_path)
    asset = catalog["assets"][0]
    archive = root / Path(*Path(asset["relative_archive_path"]).parts)
    with zipfile.ZipFile(archive, "a", compression=zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr("../escape.txt", b"must never be extracted")
    _refresh_archive_identity(root, asset)
    _save_catalog(catalog_path, catalog)

    report = verify_assets(root, catalog_path)

    result = report["assets"][0]
    assert result["status"] == "invalid"
    assert any("unsafe ZIP member" in error for error in result["errors"])
    assert not (tmp_path / "escape.txt").exists()


def test_decoded_pixel_hash_is_part_of_the_contract(tmp_path: Path) -> None:
    root, catalog_path, catalog = _make_fake_suite(tmp_path)
    catalog["assets"][0]["members"][0]["pixel_sha256"] = "0" * 64
    _save_catalog(catalog_path, catalog)

    report = verify_assets(root, catalog_path)

    result = report["assets"][0]
    assert result["status"] == "invalid"
    assert any("decoded-pixel SHA-256 mismatch" in error for error in result["errors"])
    assert report["complete"] is False


def test_missing_standalone_truth_asset_fails_complete_preflight(tmp_path: Path) -> None:
    root, catalog_path, catalog = _make_fake_suite(tmp_path)
    truth = catalog["auxiliary_truth_assets"][0]
    (root / Path(*Path(truth["relative_path"]).parts)).unlink()

    report = verify_assets(root, catalog_path)

    assert report["valid_sets"] == 25
    assert report["truth_assets"]["missing_truth_assets"] == 1
    assert report["truth_assets"]["valid_truth_assets"] == 3
    assert report["complete"] is False


def test_truth_source_archive_tampering_is_rejected_before_member_read(
    tmp_path: Path,
) -> None:
    root, catalog_path, catalog = _make_fake_suite(tmp_path)
    truth = catalog["auxiliary_truth_assets"][1]
    archive = root / Path(*Path(truth["source_archive_relative_path"]).parts)
    with archive.open("ab") as stream:
        stream.write(b"tampered outer archive")

    report = verify_assets(root, catalog_path)

    result = report["truth_assets"]["assets"][1]
    assert result["status"] == "invalid"
    assert any("source archive" in error for error in result["errors"])
    assert "observed_member_sha256" not in result
    assert report["complete"] is False


def test_missing_truth_zip_member_is_rejected_even_when_outer_identity_is_refrozen(
    tmp_path: Path,
) -> None:
    root, catalog_path, catalog = _make_fake_suite(tmp_path)
    truth = catalog["auxiliary_truth_assets"][1]
    archive = root / Path(*Path(truth["source_archive_relative_path"]).parts)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr("Sample14/not-the-command.mat", b"wrong member")
    truth["source_archive_bytes"] = archive.stat().st_size
    truth["source_archive_sha256"] = sha256_file(archive)
    _save_catalog(catalog_path, catalog)

    report = verify_assets(root, catalog_path)

    result = report["truth_assets"]["assets"][1]
    assert result["status"] == "invalid"
    assert any("missing or duplicated" in error for error in result["errors"])
    assert report["complete"] is False


def test_truth_member_byte_mismatch_is_rejected_after_outer_identity_check(
    tmp_path: Path,
) -> None:
    root, catalog_path, catalog = _make_fake_suite(tmp_path)
    truth = catalog["auxiliary_truth_assets"][1]
    archive = root / Path(*Path(truth["source_archive_relative_path"]).parts)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr(truth["member_path"], b"wrong")
    truth["source_archive_bytes"] = archive.stat().st_size
    truth["source_archive_sha256"] = sha256_file(archive)
    _save_catalog(catalog_path, catalog)

    report = verify_assets(root, catalog_path)

    result = report["truth_assets"]["assets"][1]
    assert result["status"] == "invalid"
    assert any("member byte count mismatch" in error for error in result["errors"])
    assert any("member SHA-256 mismatch" in error for error in result["errors"])
    assert report["complete"] is False
