#!/usr/bin/env python3
"""Planning, official-truth parsing, and scoring for iDICs Challenge 1.0.

The module deliberately does not import SHINARI product code.  The runner is
the only module that calls :class:`src.core.dic_engine.DICEngine`; this module
can therefore be unit-tested with small, synthetic arrays.

Official TIFF/XLSX files remain local under ``work/official_downloads``.  The
tracked ``source_catalog.json`` records the size and SHA-256 hash of each
archive and the SHA-256 hash of the decoded pixels of each member. It is the
only source used to list the 251 planned TIFFs.

The scoring rules follow Reu et al. (2018),
https://doi.org/10.1007/s11340-017-0349-0, called the primary paper in the
comments below, and the official MATLAB analysis scripts for Samples 14 and 15
(2D-DIC-Challenge-Matlab-Analysis, copyright (2018) National Technology and
Engineering Solutions of Sandia, LLC (NTESS)) distributed with the Challenge.
This module re-implements their procedure in Python; the MATLAB scripts are
not redistributed.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.io import loadmat
from scipy.signal import find_peaks


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CATALOG_PATH = HERE / "source_catalog.json"
PROTOCOL_PATH = HERE / "challenge1_protocol.json"
OFFICIAL_ROOT = HERE / "work" / "official_downloads"
TRUTH_ASSET_IDS = {
    "description": "challenge1_set_descriptions",
    "sample14": "challenge1_sample14_commanded",
    "sample15": "challenge1_sample15_commanded_line_cut",
    "sample16": "challenge1_sample16_stage_positions",
}

EXPECTED_SET_COUNT = 19
EXPECTED_TIFF_COUNT = 251
QUANTITATIVE_KINDS = {"uniform", "rotation", "step", "sample14", "sample15"}


@dataclass(frozen=True)
class CaseSpec:
    set_name: str
    kind: str
    reference_policy: str
    reference_token: str
    expected_tiffs: int


CASE_SPECS: dict[str, CaseSpec] = {
    "sample1": CaseSpec("sample1", "uniform", "fixed", "trxy_s2_00.tif", 21),
    "sample2": CaseSpec("sample2", "uniform", "fixed", "trs2_b8_00.tif", 21),
    "sample3": CaseSpec("sample3", "uniform", "fixed", "sample3 reference.tif", 12),
    "sample3b": CaseSpec("sample3b", "step", "fixed", "sample3 reference.tif", 7),
    "sample4": CaseSpec("sample4", "uniform", "fixed", "sample 4 reference.tif", 12),
    "sample5": CaseSpec("sample5", "uniform", "fixed", "sample5 reference.tif", 12),
    "sample6": CaseSpec("sample6", "uniform", "fixed", "sample 6 reference image.tif", 12),
    "sample7": CaseSpec("sample7", "uniform", "fixed", "sample7-reference image.tif", 12),
    "sample8": CaseSpec("sample8", "rotation", "sequential", "rot_s1_00.tif", 11),
    "sample9": CaseSpec("sample9", "rotation", "sequential", "sample9 reference.tif", 11),
    "sample10": CaseSpec("sample10", "profile", "fixed", "aaa_b2_00.tif", 10),
    "sample11": CaseSpec("sample11", "profile", "fixed", "aab_b2_00.tif", 10),
    "sample11b": CaseSpec("sample11b", "profile", "fixed", "sample11b reference.tif", 6),
    "sample12": CaseSpec("sample12", "diagnostic", "sequential", "oht_cfrp_00.tiff", 12),
    "sample13": CaseSpec("sample13", "diagnostic", "sequential", "-000_0.tif", 52),
    "sample14": CaseSpec("sample14", "sample14", "fixed", "sample14 reference.tif", 4),
    "sample15": CaseSpec("sample15", "sample15", "fixed", "reference.tif", 9),
    "sample16": CaseSpec("sample16", "uniform", "fixed", "0000_0-dec-avg 00000.tif", 11),
    "sample17": CaseSpec("sample17", "diagnostic", "sequential", "-0000_0.tif", 6),
}


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def pixel_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes(order="C")).hexdigest()


def coordinate_sha256(ref_x: np.ndarray, ref_y: np.ndarray) -> str:
    """Hash one ordered reference-coordinate grid in a platform-stable form."""

    x = np.asarray(ref_x, dtype="<f8")
    y = np.asarray(ref_y, dtype="<f8")
    if x.shape != y.shape:
        raise ValueError("reference coordinate arrays must have the same shape")
    shape = json.dumps(list(x.shape), separators=(",", ":")).encode("ascii")
    digest = hashlib.sha256()
    digest.update(b"shinari-c1-reference-grid-v1\0")
    digest.update(shape)
    digest.update(b"\0x\0")
    digest.update(np.ascontiguousarray(x).tobytes(order="C"))
    digest.update(b"\0y\0")
    digest.update(np.ascontiguousarray(y).tobytes(order="C"))
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def load_source_catalog(path: Path = CATALOG_PATH) -> dict[str, Any]:
    """Load the catalog only after its complete schema contract is validated."""

    from verify_assets import load_catalog

    return load_catalog(path)


def resolved_asset_path(asset_root: Path, relative_path: str) -> Path:
    """Resolve one catalog path without allowing it to escape ``asset_root``."""

    root = Path(asset_root).resolve()
    path = (root / Path(*PurePosixPath(relative_path).parts)).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"official asset path escapes asset root: {relative_path}") from exc
    return path


def _natural_key(text: str) -> tuple[Any, ...]:
    return tuple(
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", text)
    )


def _catalog_case_name(set_id: str) -> str:
    prefix = "challenge_1_0_"
    if not set_id.startswith(prefix):
        raise ValueError(f"unexpected Challenge 1.0 set id: {set_id}")
    return set_id[len(prefix) :]


def challenge1_catalog_assets(catalog: Mapping[str, Any]) -> list[dict[str, Any]]:
    assets = [dict(asset) for asset in catalog["assets"] if asset.get("challenge") == "1.0"]
    if len(assets) != EXPECTED_SET_COUNT:
        raise ValueError(
            f"Challenge 1.0 catalog must contain {EXPECTED_SET_COUNT} archives, got {len(assets)}"
        )
    found = {_catalog_case_name(str(asset["set_id"])) for asset in assets}
    if found != set(CASE_SPECS):
        raise ValueError(
            f"Challenge 1.0 case mismatch: missing={sorted(set(CASE_SPECS)-found)}, "
            f"extra={sorted(found-set(CASE_SPECS))}"
        )
    return assets


def catalog_tiff_count(catalog: Mapping[str, Any]) -> int:
    return sum(
        1
        for asset in challenge1_catalog_assets(catalog)
        for member in asset["members"]
        if member.get("kind") == "tiff"
    )


def _is_reference(spec: CaseSpec, member_path: str) -> bool:
    return spec.reference_token.casefold() in PurePosixPath(member_path).name.casefold()


def _ordered_tiff_members(spec: CaseSpec, asset: Mapping[str, Any]) -> list[dict[str, Any]]:
    members = [dict(m) for m in asset["members"] if m.get("kind") == "tiff"]
    references = [m for m in members if _is_reference(spec, str(m["path"]))]
    if len(references) != 1:
        raise ValueError(
            f"{spec.set_name}: expected exactly one reference TIFF matching "
            f"{spec.reference_token!r}, got {[m['path'] for m in references]}"
        )
    reference = references[0]
    remainder = sorted(
        (m for m in members if m is not reference),
        key=lambda m: _natural_key(str(m["path"])),
    )
    return [reference, *remainder]


def _uniform_truth(set_name: str, basename: str) -> tuple[float, float] | None:
    low = basename.casefold()
    if "reference" in low:
        return None
    if set_name == "sample1":
        match = re.search(r"_(\d{2})\.tif$", low)
        # TexGen's documented positive Y command appears as a negative TIFF
        # row displacement.  The X command remains positive.  This is
        # intentionally case-specific: Samples 3--7 use positive TIFF-row v.
        return (0.05 * int(match.group(1)), -0.05 * int(match.group(1))) if match else None
    if set_name == "sample2":
        match = re.search(r"_(\d{2})\.tif$", low)
        return (0.05 * int(match.group(1)), -0.05 * int(match.group(1))) if match else None
    if set_name in {"sample3", "sample4", "sample5"}:
        match = re.search(r"x(-?\d+(?:\.\d+)?)\s+y(-?\d+(?:\.\d+)?)", low)
        return (float(match.group(1)), float(match.group(2))) if match else None
    if set_name in {"sample6", "sample7"}:
        match = re.search(r"y(\d{2})\s+x(\d{2})", low)
        return (0.1 * int(match.group(2)), 0.1 * int(match.group(1))) if match else None
    return None


STEP_TRUTHS_PX = {
    "sample3 half005.tif": 0.05,
    "sample3 half01.tif": 0.10,
    "sample3 half02.tif": 0.20,
    "sample3 half025.tif": 0.25,
    "sample3 half05.tif": 0.50,
}


def _frame_truth_metadata(
    spec: CaseSpec,
    member_path: str,
    ordinal: int,
    stage_positions: Sequence[float],
) -> dict[str, Any]:
    basename = PurePosixPath(member_path).name
    low = basename.casefold()
    is_reference = _is_reference(spec, member_path)
    metadata: dict[str, Any] = {
        "is_reference_image": is_reference,
        "scientific_role": "unscored_diagnostic",
        "quantitatively_scored": False,
    }

    # Each of the 19 archives contributes exactly one reference TIFF.  It is
    # still passed through DIC as a zero-motion self-check, but it is not one
    # of the 232 reference-to-deformed comparisons and therefore never enters
    # the quantitative accuracy condition count.
    if is_reference:
        metadata["scientific_role"] = "reference_self_check"
        return metadata

    if spec.kind == "uniform":
        truth = _uniform_truth(spec.set_name, basename)
        if spec.set_name == "sample16":
            if ordinal >= len(stage_positions):
                raise ValueError("Sample16 has fewer official stage positions than TIFFs")
            # The stage spreadsheet reports positive stage travel while the
            # image content moves left.  Product image coordinates therefore
            # use u=-(stage_i-stage_0), v=0.
            truth = (
                -(
                    float(stage_positions[ordinal])
                    - float(stage_positions[0])
                ),
                0.0,
            )
        if truth is not None:
            metadata.update(
                scientific_role="known_uniform_translation",
                quantitatively_scored=True,
                truth_u_px=float(truth[0]),
                truth_v_px=float(truth[1]),
            )
    elif spec.kind == "rotation":
        if spec.set_name == "sample8":
            match = re.search(r"_(\d{2})\.tif$", low)
            angle = float(int(match.group(1))) if match else None
        else:
            match = re.search(r"-(\d{2})\.tif$", low)
            angle = float(int(match.group(1))) if match else None
        if angle is not None:
            metadata.update(
                scientific_role="known_rigid_rotation",
                quantitatively_scored=True,
                # Official positive rotation is expressed in a Cartesian
                # coordinate system (x right, y up).  TIFF row coordinates
                # point down, so the fitter flips y before estimating angle.
                truth_rotation_deg=angle,
            )
    elif spec.kind == "step":
        if low in STEP_TRUTHS_PX:
            metadata.update(
                scientific_role="known_vertical_displacement_step",
                quantitatively_scored=True,
                truth_vertical_step_px=STEP_TRUTHS_PX[low],
            )
        elif "half01 02" in low:
            metadata["scientific_role"] = "undocumented_mixed_step_diagnostic"
    elif spec.kind == "sample14":
        match = re.search(r"\b(l[135])\b", low)
        if match:
            metadata.update(
                scientific_role="official_lagrangian_truth_field",
                quantitatively_scored=True,
                truth_level=match.group(1).upper(),
            )
    elif spec.kind == "sample15":
        match = re.search(r"_k(\d+)_", low)
        if match:
            k_value = int(match.group(1))
            metadata.update(
                scientific_role="official_lagrangian_truth_field",
                quantitatively_scored=True,
                truth_k=k_value,
                paper_primary_case=(k_value == 250),
            )
    elif spec.set_name == "sample11b":
        match = re.search(r"tri-(\d+(?:\.\d+)?)\.tif$", low)
        if match:
            amplitude = float(match.group(1))
            metadata.update(
                scientific_role="known_triangle_displacement_and_step_strain",
                quantitatively_scored=True,
                truth_triangle_amplitude_px=amplitude,
                truth_triangle_center_x_px=256.0,
                truth_triangle_half_width_px=256.0,
                truth_strain_plateau_abs=amplitude / 256.0,
            )
    elif spec.kind == "profile":
        metadata["scientific_role"] = "truth_unavailable_profile_diagnostic"
    else:
        metadata["scientific_role"] = "truth_unavailable_completion_continuity_diagnostic"
    return metadata


def corrected_scoring_metadata(
    metadata: Mapping[str, Any],
    truths: Mapping[str, Any],
) -> dict[str, Any]:
    """Rebuild the truth metadata of a frame when rescoring a saved run.

    Only the truth values and conventions are regenerated.  The saved raw
    displacement fields and the execution index are not modified.
    """

    corrected = dict(metadata)
    set_name = str(corrected["set_name"])
    spec = CASE_SPECS[set_name]
    regenerated = _frame_truth_metadata(
        spec,
        str(corrected["member_path"]),
        int(corrected["frame_ordinal"]),
        np.asarray(truths["sample16_stage_px"], dtype=np.float64),
    )
    for key in list(corrected):
        if key.startswith("truth_") or key == "paper_primary_case":
            corrected.pop(key)
    corrected.update(regenerated)
    corrected["truth_metadata_revision"] = "official-coordinate-and-formula-v3"
    return corrected


def build_official_plan(
    catalog: Mapping[str, Any],
    stage_positions: Sequence[float],
) -> list[dict[str, Any]]:
    """Build the complete 251-TIFF plan directly from the frozen catalog."""

    plan: list[dict[str, Any]] = []
    assets = sorted(
        challenge1_catalog_assets(catalog),
        key=lambda a: _natural_key(_catalog_case_name(str(a["set_id"]))),
    )
    for asset in assets:
        set_name = _catalog_case_name(str(asset["set_id"]))
        spec = CASE_SPECS[set_name]
        members = _ordered_tiff_members(spec, asset)
        if len(members) != spec.expected_tiffs:
            raise ValueError(
                f"{set_name}: expected {spec.expected_tiffs} TIFFs, got {len(members)}"
            )
        for ordinal, member in enumerate(members):
            member_path = str(member["path"])
            entry = {
                "job_index": len(plan),
                "set_name": set_name,
                "set_kind": spec.kind,
                "reference_policy": spec.reference_policy,
                "frame_ordinal": ordinal,
                "member_path": member_path,
                "expected_shape": list(member["shape"]),
                "expected_dtype": str(member["dtype"]),
                "expected_pixel_sha256": str(member["pixel_sha256"]),
                "archive_name": str(asset["archive_name"]),
                "archive_relative_path": str(asset["relative_archive_path"]),
                "archive_sha256": str(asset["archive_sha256"]),
                "archive_bytes": int(asset["archive_bytes"]),
            }
            entry.update(_frame_truth_metadata(spec, member_path, ordinal, stage_positions))
            plan.append(entry)
    if len(plan) != EXPECTED_TIFF_COUNT:
        raise ValueError(f"official plan must contain {EXPECTED_TIFF_COUNT} TIFFs, got {len(plan)}")
    if {p["set_name"] for p in plan} != set(CASE_SPECS):
        raise ValueError("official plan does not contain all 19 Challenge 1.0 sets")
    return plan


# ---------------------------------------------------------------------------
# Minimal XLSX reader using the Python standard library
# ---------------------------------------------------------------------------

_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _xlsx_col_index(cell_ref: str) -> int:
    match = re.match(r"([A-Z]+)", cell_ref.upper())
    if not match:
        raise ValueError(f"invalid XLSX cell reference: {cell_ref}")
    value = 0
    for char in match.group(1):
        value = value * 26 + (ord(char) - ord("A") + 1)
    return value - 1


def read_xlsx_sheet(source: Path | bytes, sheet_name: str) -> list[list[Any]]:
    """Read values from one worksheet using only the Python standard library."""

    source_label = str(source) if isinstance(source, Path) else "in-memory XLSX"
    archive_source: Path | io.BytesIO = (
        source if isinstance(source, Path) else io.BytesIO(source)
    )
    with zipfile.ZipFile(archive_source) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for si in root.findall(f"{{{_MAIN_NS}}}si"):
                shared.append("".join(node.text or "" for node in si.iter(f"{{{_MAIN_NS}}}t")))

        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in rels.findall(f"{{{_PKG_REL_NS}}}Relationship")
        }
        target: str | None = None
        sheets = workbook.find(f"{{{_MAIN_NS}}}sheets")
        if sheets is None:
            raise ValueError(f"XLSX workbook contains no sheets: {source_label}")
        for sheet in sheets:
            if sheet.attrib.get("name") == sheet_name:
                rel_id = sheet.attrib.get(f"{{{_REL_NS}}}id")
                target = targets.get(str(rel_id))
                break
        if target is None:
            raise ValueError(f"worksheet {sheet_name!r} not found in {source_label}")
        target = target.replace("\\", "/")
        if target.startswith("/"):
            sheet_member = target.lstrip("/")
        elif target.startswith("xl/"):
            sheet_member = target
        else:
            sheet_member = f"xl/{target}"
        sheet_root = ET.fromstring(archive.read(sheet_member))

        sparse_rows: list[dict[int, Any]] = []
        max_col = -1
        for row in sheet_root.findall(f".//{{{_MAIN_NS}}}sheetData/{{{_MAIN_NS}}}row"):
            sparse: dict[int, Any] = {}
            for cell in row.findall(f"{{{_MAIN_NS}}}c"):
                col = _xlsx_col_index(cell.attrib["r"])
                cell_type = cell.attrib.get("t")
                if cell_type == "inlineStr":
                    inline = cell.find(f"{{{_MAIN_NS}}}is")
                    value: Any = "" if inline is None else "".join(
                        node.text or "" for node in inline.iter(f"{{{_MAIN_NS}}}t")
                    )
                else:
                    value_node = cell.find(f"{{{_MAIN_NS}}}v")
                    if value_node is None or value_node.text is None:
                        value = None
                    elif cell_type == "s":
                        value = shared[int(value_node.text)]
                    elif cell_type in {"str", "e"}:
                        value = value_node.text
                    elif cell_type == "b":
                        value = value_node.text == "1"
                    else:
                        number = float(value_node.text)
                        value = int(number) if number.is_integer() else number
                sparse[col] = value
                max_col = max(max_col, col)
            sparse_rows.append(sparse)
        return [[row.get(col) for col in range(max_col + 1)] for row in sparse_rows]


def _find_header(rows: Sequence[Sequence[Any]], required: Sequence[str]) -> tuple[int, dict[str, int]]:
    required_folded = [value.casefold() for value in required]
    for row_index, row in enumerate(rows):
        labels: dict[str, int] = {}
        for col, value in enumerate(row):
            if value is not None:
                # Sample14 has three blocks that each contain an "X" header.
                # The official Lagrangian comparison block is the first one.
                labels.setdefault(str(value).strip().casefold(), col)
        if all(key in labels for key in required_folded):
            return row_index, {name: labels[name.casefold()] for name in required}
    raise ValueError(f"could not find XLSX header columns: {required}")


def parse_sample14_truth_rows(rows: Sequence[Sequence[Any]]) -> dict[str, dict[str, np.ndarray]]:
    required = ["X", "L1 u", "L1 exx", "L3 u", "L3 exx", "L5 u", "L5 exx"]
    header_row, columns = _find_header(rows, required)
    values: list[list[float]] = []
    for row in rows[header_row + 1 :]:
        try:
            x_value = float(row[columns["X"]])
        except (TypeError, ValueError, IndexError):
            continue
        numeric_row = [x_value]
        for name in required[1:]:
            try:
                numeric_row.append(float(row[columns[name]]))
            except (TypeError, ValueError, IndexError):
                numeric_row.append(float("nan"))
        values.append(numeric_row)
    array = np.asarray(values, dtype=np.float64)
    if array.shape[0] < 100 or array.shape[1] != 7:
        raise ValueError(f"Sample14 official truth is incomplete: shape={array.shape}")
    if np.any(np.diff(array[:, 0]) <= 0):
        raise ValueError("Sample14 official X coordinates must be strictly increasing")
    output: dict[str, dict[str, np.ndarray]] = {}
    for index, level in enumerate(("L1", "L3", "L5")):
        u = array[:, 1 + 2 * index].copy()
        exx = array[:, 2 + 2 * index].copy()
        imputed = {"u": int((~np.isfinite(u)).sum()), "exx": int((~np.isfinite(exx)).sum())}
        for values_column in (u, exx):
            finite = np.isfinite(values_column)
            if finite.sum() < values_column.size - 3:
                raise ValueError(f"Sample14 {level} truth has too many missing values")
            if not finite.all():
                values_column[~finite] = np.interp(
                    array[~finite, 0], array[finite, 0], values_column[finite]
                )
        output[level] = {
            "x_px": array[:, 0].copy(),
            "u_px": u,
            "exx": exx,
            "imputed_u_count": np.asarray(imputed["u"]),
            "imputed_exx_count": np.asarray(imputed["exx"]),
        }
    return output


def parse_sample15_euler_rows(rows: Sequence[Sequence[Any]]) -> dict[int, dict[str, np.ndarray]]:
    required = ["y", "k50", "k100", "k150", "k200", "k250", "k300", "k350", "k400"]
    header_row, columns = _find_header(rows, required)
    values: list[list[float]] = []
    for row in rows[header_row + 1 :]:
        try:
            values.append([float(row[columns[name]]) for name in required])
        except (TypeError, ValueError, IndexError):
            continue
    array = np.asarray(values, dtype=np.float64)
    if array.shape[0] < 100 or array.shape[1] != 9:
        raise ValueError(f"Sample15 commanded data are incomplete: shape={array.shape}")
    if np.any(np.diff(array[:, 0]) <= 0):
        raise ValueError("Sample15 Eulerian y coordinates must be strictly increasing")
    return {
        int(name[1:]): {"y_px": array[:, 0].copy(), "v_euler_px": array[:, index].copy()}
        for index, name in enumerate(required[1:], start=1)
    }


def euler_to_lagrange_pchip(y_euler: np.ndarray, v_euler: np.ndarray) -> dict[str, np.ndarray]:
    """Follow the official Sample15 Euler-to-Lagrange PCHIP procedure.

    Interpolate the Eulerian gradient dv/dy to Lagrangian positions, without
    converting it to dv/dY. This is the official commanded-strain convention,
    not the derivative of the returned Lagrangian displacement.
    """

    y_euler = np.asarray(y_euler, dtype=np.float64)
    v_euler = np.asarray(v_euler, dtype=np.float64)
    if y_euler.ndim != 1 or v_euler.shape != y_euler.shape:
        raise ValueError("Sample15 Eulerian y/v inputs must be same-length vectors")
    if np.any(np.diff(y_euler) <= 0):
        raise ValueError("Eulerian y coordinates must be strictly increasing")
    eyy_euler = np.empty_like(v_euler)
    eyy_euler[0] = 0.0
    eyy_euler[1:] = np.diff(v_euler) / np.diff(y_euler)
    y_lagrange_source = y_euler - v_euler
    if np.any(np.diff(y_lagrange_source) <= 0):
        raise ValueError("Euler-to-Lagrange source coordinates are not monotonic")
    v_lagrange = PchipInterpolator(y_lagrange_source, v_euler, extrapolate=True)(y_euler)
    eyy_lagrange = PchipInterpolator(y_lagrange_source, eyy_euler, extrapolate=True)(y_euler)
    return {
        "y_px": y_euler.copy(),
        "v_px": np.asarray(v_lagrange, dtype=np.float64),
        "eyy": np.asarray(eyy_lagrange, dtype=np.float64),
    }


def parse_sample16_stage_rows(rows: Sequence[Sequence[Any]]) -> np.ndarray:
    start: int | None = None
    for row_index, row in enumerate(rows):
        if row and str(row[0]).strip().casefold() == "stage position (pixels)":
            start = row_index + 1
            break
    if start is None:
        raise ValueError("Sample16 stage-position header was not found")
    values: list[float] = []
    for row in rows[start:]:
        try:
            values.append(float(row[0]))
        except (TypeError, ValueError, IndexError):
            continue
    if len(values) != 11:
        raise ValueError(f"Sample16 requires 11 stage positions, got {len(values)}")
    return np.asarray(values, dtype=np.float64)


def load_sample14_matlab_l5_truth(
    xlsx_l5: Mapping[str, np.ndarray],
    mat_payload: bytes,
) -> dict[str, np.ndarray]:
    """Load high-precision Sample14 L5 truth and cross-check workbook rounding.

    The set-description workbook supplies all three Lagrangian truth levels.
    For L5 scoring, the distributed MATLAB command values provide higher
    precision and are checked against the workbook before use.
    """

    values = np.asarray(
        loadmat(io.BytesIO(mat_payload))["Sample14Commanded"], dtype=np.float64
    )
    if values.shape != (2048, 3):
        raise ValueError(f"unexpected Sample14Commanded shape: {values.shape}")
    x_euler, u_euler, exx_microstrain_euler = values.T
    x_lagrange_source = x_euler - u_euler
    u_lagrange = CubicSpline(x_lagrange_source, u_euler)(x_euler)
    exx_lagrange = CubicSpline(x_lagrange_source, exx_microstrain_euler)(x_euler) * 1e-6
    decimated = np.arange(0, x_euler.size, 5)
    output = {
        "x_px": x_euler[decimated].copy(),
        "u_px": u_lagrange[decimated].copy(),
        "exx": exx_lagrange[decimated].copy(),
    }
    xlsx_x = np.asarray(xlsx_l5["x_px"], dtype=np.float64)
    indices = np.searchsorted(output["x_px"], xlsx_x)
    if not np.array_equal(output["x_px"][indices], xlsx_x):
        raise ValueError("Sample14 workbook and MATLAB command x grids do not align")
    max_u_difference = float(
        np.max(np.abs(output["u_px"][indices] - np.asarray(xlsx_l5["u_px"], dtype=np.float64)))
    )
    max_exx_difference = float(
        np.max(np.abs(output["exx"][indices] - np.asarray(xlsx_l5["exx"], dtype=np.float64)))
    )
    if max_u_difference > 1e-5 or max_exx_difference > 3e-7:
        raise ValueError(
            "Sample14 workbook and MATLAB L5 truth disagree beyond documented rounding: "
            f"u={max_u_difference}, exx={max_exx_difference}"
        )
    output["xlsx_rounding_max_abs_u_px"] = np.asarray(max_u_difference)
    output["xlsx_rounding_max_abs_exx"] = np.asarray(max_exx_difference)
    return output


def load_official_truth_with_identity(
    asset_root: Path = OFFICIAL_ROOT,
    catalog: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load truth only from bytes proven identical to the frozen catalog."""

    from verify_assets import load_verified_auxiliary_truth_bytes

    frozen_catalog = dict(catalog) if catalog is not None else load_source_catalog()
    identity, payloads = load_verified_auxiliary_truth_bytes(
        Path(asset_root), frozen_catalog
    )
    if identity["complete"] is not True:
        failures = [
            f"{asset['asset_id']}: {', '.join(asset['errors'])}"
            for asset in identity["assets"]
            if asset["status"] != "valid"
        ]
        raise ValueError(
            "official Challenge 1 truth asset identity verification failed: "
            + "; ".join(failures)
        )
    sample14_rows = read_xlsx_sheet(
        payloads[TRUTH_ASSET_IDS["description"]], "Sample14_EulerCorrected"
    )
    sample15_rows = read_xlsx_sheet(
        payloads[TRUTH_ASSET_IDS["sample15"]], "Sheet1"
    )
    sample16_rows = read_xlsx_sheet(
        payloads[TRUTH_ASSET_IDS["sample16"]], "Sheet1"
    )
    sample15_euler = parse_sample15_euler_rows(sample15_rows)
    sample14 = parse_sample14_truth_rows(sample14_rows)
    truths = {
        "sample14": sample14,
        "sample14_matlab_l5": load_sample14_matlab_l5_truth(
            sample14["L5"], payloads[TRUTH_ASSET_IDS["sample14"]]
        ),
        "sample15": {
            k_value: euler_to_lagrange_pchip(values["y_px"], values["v_euler_px"])
            for k_value, values in sample15_euler.items()
        },
        "sample16_stage_px": parse_sample16_stage_rows(sample16_rows),
    }
    return truths, identity


def load_official_truth(
    asset_root: Path = OFFICIAL_ROOT,
    catalog: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    truths, _ = load_official_truth_with_identity(asset_root, catalog)
    return truths


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _finite_or_none(value: float | np.floating[Any]) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _percentile_or_none(values: np.ndarray, percentile: float) -> float | None:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return _finite_or_none(np.percentile(finite, percentile)) if finite.size else None


def error_metrics(
    measured: np.ndarray,
    truth: np.ndarray | float,
    planned_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    measured = np.asarray(measured, dtype=np.float64)
    truth_array = np.broadcast_to(np.asarray(truth, dtype=np.float64), measured.shape)
    planned = np.ones(measured.shape, dtype=bool) if planned_mask is None else np.asarray(planned_mask, bool)
    if planned.shape != measured.shape:
        raise ValueError("planned_mask shape differs from measurement shape")
    valid = planned & np.isfinite(measured) & np.isfinite(truth_array)
    planned_n = int(planned.sum())
    valid_n = int(valid.sum())
    error = measured[valid] - truth_array[valid]
    squared_sum = float(np.dot(error, error)) if valid_n else 0.0
    return {
        "planned_point_count": planned_n,
        "valid_point_count": valid_n,
        "failed_point_count": planned_n - valid_n,
        "valid_fraction": (valid_n / planned_n) if planned_n else 0.0,
        "mean_bias": _finite_or_none(np.mean(error)) if valid_n else None,
        "standard_deviation": _finite_or_none(np.std(error, ddof=0)) if valid_n else None,
        "rmse_valid_points": _finite_or_none(math.sqrt(squared_sum / valid_n)) if valid_n else None,
        # This reproduces the denominator convention in the official
        # Sample14/15 MATLAB scripts.  Missing values do not silently shrink
        # n; counts are always emitted beside the value.
        "rmse_official_planned_denominator": (
            _finite_or_none(math.sqrt(squared_sum / planned_n)) if planned_n else None
        ),
        "max_abs_error": _finite_or_none(np.max(np.abs(error))) if valid_n else None,
    }


def rigid_fit_reference_to_tracked(
    ref_x: np.ndarray,
    ref_y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    planned_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit a 2-D rigid transform after converting image rows to Cartesian y.

    The rotation follows Kabsch (1976),
    https://doi.org/10.1107/S0567739476001873, computed by SVD; reflections
    are excluded by the sign of the determinant.
    """

    ref_x = np.asarray(ref_x, float)
    ref_y = np.asarray(ref_y, float)
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    planned = np.ones(ref_x.shape, bool) if planned_mask is None else np.asarray(planned_mask, bool)
    valid = planned & np.isfinite(ref_x) & np.isfinite(ref_y) & np.isfinite(u) & np.isfinite(v)
    planned_n = int(planned.sum())
    valid_n = int(valid.sum())
    if valid_n < 3:
        return {
            "planned_point_count": planned_n,
            "valid_point_count": valid_n,
            "failed_point_count": planned_n - valid_n,
            "valid_fraction": valid_n / planned_n if planned_n else 0.0,
            "rotation_deg_cartesian": None,
            "translation_x_px": None,
            "translation_y_cartesian_px": None,
            "residual_rmse_valid_px": None,
            "residual_rmse_planned_denominator_px": None,
        }
    source = np.column_stack([ref_x[valid], -ref_y[valid]])
    target = np.column_stack([ref_x[valid] + u[valid], -(ref_y[valid] + v[valid])])
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    covariance = (source - source_mean).T @ (target - target_mean)
    left, _, right_t = np.linalg.svd(covariance)
    rotation = right_t.T @ left.T
    if np.linalg.det(rotation) < 0:
        right_t[-1, :] *= -1
        rotation = right_t.T @ left.T
    translation = target_mean - source_mean @ rotation.T
    predicted = source @ rotation.T + translation
    residual = np.linalg.norm(predicted - target, axis=1)
    squared_sum = float(np.dot(residual, residual))
    return {
        "planned_point_count": planned_n,
        "valid_point_count": valid_n,
        "failed_point_count": planned_n - valid_n,
        "valid_fraction": valid_n / planned_n if planned_n else 0.0,
        "rotation_deg_cartesian": float(math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))),
        "translation_x_px": float(translation[0]),
        "translation_y_cartesian_px": float(translation[1]),
        "residual_rmse_valid_px": float(math.sqrt(squared_sum / valid_n)),
        "residual_rmse_planned_denominator_px": float(math.sqrt(squared_sum / planned_n)),
    }


def _official_line_cut_metrics(
    coordinate: np.ndarray,
    measured: np.ndarray,
    truth: np.ndarray,
    averaging_mask: np.ndarray,
    bias_coordinate_bounds: tuple[float, float],
    standard_deviation_ddof: int,
) -> dict[str, Any]:
    """Reproduce the official line-cut mean, noise, and maximum bias.

    ``coordinate`` is the coordinate retained after averaging: x for
    Sample14 and y for Sample15.  Noise is averaged over every reported line,
    while maximum bias is evaluated only inside the paper's stated bounds.
    The averaging and bias ranges follow the distributed MATLAB line-cut scripts.
    """

    coordinate = np.asarray(coordinate, dtype=np.float64)
    measured = np.asarray(measured, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    averaging = np.asarray(averaging_mask, dtype=bool) & np.isfinite(coordinate)
    unique = np.unique(coordinate[averaging])
    line_records: list[tuple[float, float | None, float | None]] = []
    for value in unique:
        line = averaging & np.isclose(coordinate, value)
        valid = line & np.isfinite(measured) & np.isfinite(truth)
        if not valid.any():
            line_records.append((float(value), None, None))
            continue
        bias = float(np.mean(measured[valid]) - np.mean(truth[valid]))
        deviation = (
            float(np.std(measured[valid], ddof=standard_deviation_ddof))
            if int(valid.sum()) > standard_deviation_ddof
            else None
        )
        line_records.append((float(value), bias, deviation))

    lower, upper = map(float, bias_coordinate_bounds)
    bias_records = [
        bias
        for coordinate_value, bias, _ in line_records
        if lower <= coordinate_value <= upper and bias is not None
    ]
    planned_bias_lines = sum(lower <= value <= upper for value, _, _ in line_records)
    deviations = [deviation for _, _, deviation in line_records if deviation is not None]
    return {
        "averaging_coordinate": "orthogonal image lines selected by the caller",
        "standard_deviation_ddof": int(standard_deviation_ddof),
        "planned_line_count_for_noise": int(unique.size),
        "valid_line_count_for_noise": len(deviations),
        "missing_line_count_for_noise": int(unique.size) - len(deviations),
        "mean_within_line_standard_deviation": (
            float(np.mean(deviations)) if deviations else None
        ),
        "bias_coordinate_bounds_px": [lower, upper],
        "planned_line_count_for_bias": int(planned_bias_lines),
        "valid_line_count_for_bias": len(bias_records),
        "missing_line_count_for_bias": int(planned_bias_lines) - len(bias_records),
        "max_abs_line_mean_bias": max(map(abs, bias_records)) if bias_records else None,
    }


def _base_diagnostics(raw: Mapping[str, np.ndarray]) -> dict[str, Any]:
    u = np.asarray(raw["u"], float)
    v = np.asarray(raw["v"], float)
    correlation = np.asarray(raw["correlation"], float)
    valid = np.isfinite(u) & np.isfinite(v)
    jumps: list[np.ndarray] = []
    for axis in (0, 1):
        du = np.diff(u, axis=axis)
        dv = np.diff(v, axis=axis)
        jumps.append(np.hypot(du, dv))
    jump_values = np.concatenate([value.ravel() for value in jumps]) if jumps else np.array([])
    return {
        "planned_point_count": int(u.size),
        "valid_point_count": int(valid.sum()),
        "failed_point_count": int(u.size - valid.sum()),
        "valid_fraction": float(valid.mean()) if u.size else 0.0,
        "correlation_median": _percentile_or_none(correlation[valid], 50),
        "correlation_p05": _percentile_or_none(correlation[valid], 5),
        "median_u_px": _percentile_or_none(u, 50),
        "median_v_px": _percentile_or_none(v, 50),
        "neighbor_vector_jump_p50_px": _percentile_or_none(jump_values, 50),
        "neighbor_vector_jump_p95_px": _percentile_or_none(jump_values, 95),
    }


def score_uniform(raw: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> dict[str, Any]:
    u_metrics = error_metrics(raw["u"], float(metadata["truth_u_px"]))
    v_metrics = error_metrics(raw["v"], float(metadata["truth_v_px"]))
    u_error = np.asarray(raw["u"], float) - float(metadata["truth_u_px"])
    v_error = np.asarray(raw["v"], float) - float(metadata["truth_v_px"])
    pair_valid = np.isfinite(u_error) & np.isfinite(v_error)
    planned_n = int(u_error.size)
    squared = float(np.sum(u_error[pair_valid] ** 2 + v_error[pair_valid] ** 2))
    return {
        "metric_family": "known_uniform_translation",
        "truth_u_px": float(metadata["truth_u_px"]),
        "truth_v_px": float(metadata["truth_v_px"]),
        "u": u_metrics,
        "v": v_metrics,
        "vector_valid_point_count": int(pair_valid.sum()),
        "vector_failed_point_count": planned_n - int(pair_valid.sum()),
        "vector_rmse_official_planned_denominator_px": math.sqrt(squared / planned_n),
    }


def score_sample16(
    raw: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    subset_size: int,
) -> dict[str, Any]:
    """Score stage travel using the field mean and retain boundary failures.

    The primary paper notes that lens distortion makes the later Sample16
    fields non-uniform while their mean remains correct.  Therefore the mean
    horizontal displacement is primary.  Pointwise spread and gross errors
    are reported as diagnostics, not as stage error.
    """

    u = np.asarray(raw["u"], dtype=np.float64)
    v = np.asarray(raw["v"], dtype=np.float64)
    ref_x = np.asarray(raw["ref_x"], dtype=np.float64)
    ref_y = np.asarray(raw["ref_y"], dtype=np.float64)
    truth_u = float(metadata["truth_u_px"])
    truth_v = float(metadata["truth_v_px"])
    # Horizontal stage travel is the primary Sample16 quantity.  A missing
    # vertical diagnostic must not discard an otherwise valid horizontal
    # measurement from the primary mean or its failure denominator.
    u_valid = np.isfinite(u)
    u_metrics = error_metrics(u, truth_u)
    v_metrics = error_metrics(v, truth_v)
    gross_threshold = 0.1
    gross = u_valid & (np.abs(u - truth_u) > gross_threshold)

    expected_shape = metadata.get("expected_shape")
    if isinstance(expected_shape, Sequence) and len(expected_shape) == 2:
        height, width = int(expected_shape[0]), int(expected_shape[1])
        half = int(subset_size) // 2
        tracked_x = ref_x + truth_u
        tracked_y = ref_y + truth_v
        support_inside = (
            (tracked_x - half >= 0)
            & (tracked_x + half <= width - 1)
            & (tracked_y - half >= 0)
            & (tracked_y + half <= height - 1)
        )
    else:
        support_inside = np.ones(u.shape, dtype=bool)
    boundary_at_risk = ~support_inside
    interior = support_inside
    boundary_valid = boundary_at_risk & u_valid

    return {
        "metric_family": "official_sample16_stage_mean_translation",
        "truth_u_px": truth_u,
        "truth_v_px": truth_v,
        "coordinate_mapping": (
            "official positive stage travel maps to negative image-coordinate horizontal u; v remains zero"
        ),
        "primary_mean_horizontal_u": {
            "measured_mean_u_px": _finite_or_none(np.mean(u[u_valid])) if u_valid.any() else None,
            "measured_median_u_px": _finite_or_none(np.median(u[u_valid])) if u_valid.any() else None,
            "mean_bias_px": u_metrics["mean_bias"],
            "field_standard_deviation_px": u_metrics["standard_deviation"],
            "planned_point_count": u_metrics["planned_point_count"],
            "valid_point_count": u_metrics["valid_point_count"],
            "failed_point_count": u_metrics["failed_point_count"],
            "valid_fraction": u_metrics["valid_fraction"],
        },
        "vertical_zero_motion_diagnostic": v_metrics,
        "all_output_pointwise_diagnostic": {
            "u": u_metrics,
            "gross_error_threshold_px": gross_threshold,
            "gross_error_count": int(gross.sum()),
            "gross_error_fraction_of_planned": float(gross.sum() / u.size) if u.size else 0.0,
            "missing_points_are_reported_separately": True,
        },
        "commanded_support_boundary_diagnostic": {
            "definition": (
                "subset support would cross an image edge at the commanded mean displacement"
            ),
            "planned_boundary_at_risk_count": int(boundary_at_risk.sum()),
            "valid_boundary_at_risk_count": int(boundary_valid.sum()),
            "gross_error_count_at_boundary": int((gross & boundary_at_risk).sum()),
            "max_abs_u_error_at_boundary_px": (
                _finite_or_none(np.max(np.abs(u[boundary_valid] - truth_u)))
                if boundary_valid.any()
                else None
            ),
            "interior_u": error_metrics(u, truth_u, interior),
        },
    }


def score_sample11b_triangle(
    raw: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Score the documented triangular u field and its two strain plateaus."""

    ref_x = np.asarray(raw["ref_x"], dtype=np.float64)
    amplitude = float(metadata["truth_triangle_amplitude_px"])
    center = float(metadata["truth_triangle_center_x_px"])
    half_width = float(metadata["truth_triangle_half_width_px"])
    plateau = float(metadata["truth_strain_plateau_abs"])
    truth_u = amplitude * np.clip(1.0 - np.abs(ref_x - center) / half_width, 0.0, 1.0)
    truth_exx = np.where(ref_x < center, plateau, -plateau)
    defined_strain = ~np.isclose(ref_x, center)
    left = defined_strain & (ref_x < center)
    right = defined_strain & (ref_x > center)
    exx = np.asarray(raw["exx"], dtype=np.float64)

    def plateau_summary(mask: np.ndarray, truth_value: float) -> dict[str, Any]:
        valid = mask & np.isfinite(exx)
        planned_n = int(mask.sum())
        valid_n = int(valid.sum())
        mean_value = float(np.mean(exx[valid])) if valid_n else None
        return {
            "truth_exx": truth_value,
            "measured_mean_exx": mean_value,
            "mean_bias": None if mean_value is None else mean_value - truth_value,
            "standard_deviation": float(np.std(exx[valid], ddof=0)) if valid_n else None,
            "planned_point_count": planned_n,
            "valid_point_count": valid_n,
            "failed_point_count": planned_n - valid_n,
        }

    return {
        "metric_family": "official_sample11b_triangle_and_step_strain",
        "truth_source": (
            "primary-paper Figure 28 and caption: triangular u field centered at x=256 px; "
            "Tri-A has commanded strain plateaus +/-A/256"
        ),
        "truth_triangle_amplitude_px": amplitude,
        "truth_triangle_center_x_px": center,
        "truth_strain_plateau_abs": plateau,
        "displacement_u": error_metrics(raw["u"], truth_u),
        "vertical_zero_motion": error_metrics(raw["v"], 0.0),
        "strain_exx_step_including_filter_rolloff": error_metrics(
            exx, truth_exx, defined_strain
        ),
        "left_positive_strain_plateau": plateau_summary(left, plateau),
        "right_negative_strain_plateau": plateau_summary(right, -plateau),
        "undefined_center_line_excluded_count": int((~defined_strain).sum()),
    }


def score_rotation(raw: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Score Samples 8/9 with the official per-subset angle equation.

    Appendix A.5 defines the angle at each reported subset center as
    ``atan(hypot(u,v) / hypot(x-256,y-256))``.  A subset exactly at the
    rotation center has a zero denominator, so it is outside the mathematical
    domain rather than an analysis failure.  Missing displacement values at
    every other planned center remain explicit failures.  The rigid-transform
    fit is retained only as a supplementary diagnostic; it is not the primary
    official accuracy measure.
    """

    truth_angle = float(metadata["truth_rotation_deg"])
    ref_x = np.asarray(raw["ref_x"], dtype=np.float64)
    ref_y = np.asarray(raw["ref_y"], dtype=np.float64)
    u = np.asarray(raw["u"], dtype=np.float64)
    v = np.asarray(raw["v"], dtype=np.float64)
    radius = np.hypot(ref_x - 256.0, ref_y - 256.0)
    metric_domain = np.isfinite(radius) & (radius > 0.0)
    valid = metric_domain & np.isfinite(u) & np.isfinite(v)
    measured_angles = np.degrees(
        np.arctan2(np.hypot(u[valid], v[valid]), radius[valid])
    )
    angle_errors = measured_angles - truth_angle
    planned_angle_n = int(metric_domain.sum())
    valid_angle_n = int(valid.sum())
    official_angle = {
        "formula": (
            "theta_deg = atan(hypot(u,v) / hypot(x-256,y-256)) * 180/pi"
        ),
        "truth_rotation_deg": truth_angle,
        "rotation_center_image_px": [256.0, 256.0],
        "planned_point_count": planned_angle_n,
        "valid_point_count": valid_angle_n,
        "failed_point_count": planned_angle_n - valid_angle_n,
        "valid_fraction": (
            float(valid_angle_n / planned_angle_n) if planned_angle_n else 0.0
        ),
        "undefined_center_point_count": int((np.isfinite(radius) & (radius == 0.0)).sum()),
        "invalid_reference_coordinate_count": int((~np.isfinite(radius)).sum()),
        "center_point_handling": (
            "r=0 makes the official equation undefined; such centers are excluded from "
            "the angle-metric domain and reported separately"
        ),
        "missing_displacement_handling": (
            "non-finite u or v inside the angle-metric domain is not imputed; it remains "
            "in failed_point_count and is excluded from the mean and sample standard deviation"
        ),
        "measured_angle_mean_deg": (
            float(np.mean(measured_angles)) if measured_angles.size else None
        ),
        "angle_error_mean_deg": (
            float(np.mean(angle_errors)) if angle_errors.size else None
        ),
        "angle_error_sample_standard_deviation_deg": (
            float(np.std(angle_errors, ddof=1)) if angle_errors.size >= 2 else None
        ),
        "standard_deviation_denominator": (
            "valid_point_count - 1 (sample standard deviation); unavailable for fewer than two valid points"
        ),
    }

    fitted = rigid_fit_reference_to_tracked(ref_x, ref_y, u, v)
    measured_fit = fitted["rotation_deg_cartesian"]
    fitted["rotation_bias_deg"] = (
        None if measured_fit is None else float(measured_fit - truth_angle)
    )
    fitted["role"] = "supplementary rigid-transform diagnostic; not the official primary metric"

    # The primary paper states that Samples 8 and 9 rotate about the image
    # center, and Appendix A gives that center explicitly as (256, 256) px.
    # Convert the positive Cartesian rotation into TIFF row coordinates.
    theta = math.radians(truth_angle)
    cosine, sine = math.cos(theta), math.sin(theta)
    dx = ref_x - 256.0
    dy = ref_y - 256.0
    truth_u = (cosine - 1.0) * dx + sine * dy
    truth_v = -sine * dx + (cosine - 1.0) * dy
    u_metrics = error_metrics(raw["u"], truth_u)
    v_metrics = error_metrics(raw["v"], truth_v)
    u_error = u - truth_u
    v_error = v - truth_v
    vector_valid = np.isfinite(u_error) & np.isfinite(v_error)
    planned_n = int(u_error.size)
    vector_sum = float(np.sum(u_error[vector_valid] ** 2 + v_error[vector_valid] ** 2))
    return {
        "metric_family": "official_pointwise_rotation_angle",
        "truth_rotation_deg": truth_angle,
        "official_pointwise_angle": official_angle,
        "truth_source_note": (
            "Primary paper Section 4.5 and Appendix A.5: rotation about image center; "
            "Appendix equation uses (x-256),(y-256)."
        ),
        "displacement_u_supplementary": u_metrics,
        "displacement_v_supplementary": v_metrics,
        "vector_displacement_rmse_official_planned_denominator_px_supplementary": (
            math.sqrt(vector_sum / planned_n) if planned_n else None
        ),
        "auxiliary_rigid_transform_fit": fitted,
    }


def score_step(
    raw: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    subset_size: int,
) -> dict[str, Any]:
    ref_y = np.asarray(raw["ref_y"], float)
    v = np.asarray(raw["v"], float)
    midpoint = 0.5 * (float(np.nanmin(ref_y)) + float(np.nanmax(ref_y)))
    exclusion = 0.5 * float(subset_size)
    top = ref_y < midpoint - exclusion
    bottom = ref_y > midpoint + exclusion
    top_valid = top & np.isfinite(v)
    bottom_valid = bottom & np.isfinite(v)
    recovered = (
        float(np.mean(v[bottom_valid]) - np.mean(v[top_valid]))
        if top_valid.any() and bottom_valid.any()
        else None
    )
    truth = float(metadata["truth_vertical_step_px"])
    planned_n = int(top.sum() + bottom.sum())
    valid_n = int(top_valid.sum() + bottom_valid.sum())
    return {
        "metric_family": "known_vertical_displacement_step",
        "truth_vertical_step_px": truth,
        "recovered_vertical_step_px": recovered,
        "step_bias_px": None if recovered is None else recovered - truth,
        "planned_plateau_point_count": planned_n,
        "valid_plateau_point_count": valid_n,
        "failed_plateau_point_count": planned_n - valid_n,
        "plateau_valid_fraction": valid_n / planned_n if planned_n else 0.0,
        "top_v_standard_deviation_px": (
            float(np.std(v[top_valid], ddof=0)) if top_valid.any() else None
        ),
        "bottom_v_standard_deviation_px": (
            float(np.std(v[bottom_valid], ddof=0)) if bottom_valid.any() else None
        ),
    }


def score_sample14(
    raw: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    truth: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    ref_x = np.asarray(raw["ref_x"], float)
    ref_y = np.asarray(raw["ref_y"], float)
    # Official 39,000-point region: 390 x columns (50..1995, 5 px)
    # times 100 y rows (50..545, 5 px).  One comment in the distributed
    # MATLAB file says 445, but its executable index slice is 11:110 and the
    # primary paper explicitly states 39,000 points; both establish 545.
    official_region = (ref_x >= 50) & (ref_x <= 1995) & (ref_y >= 50) & (ref_y <= 545)
    u_truth = np.interp(ref_x, truth["x_px"], truth["u_px"])
    exx_truth = np.interp(ref_x, truth["x_px"], truth["exx"])
    u_metrics = error_metrics(raw["u"], u_truth, official_region)
    exx_metrics = error_metrics(raw["exx"], exx_truth, official_region)
    # Official Sample14_LineCut.m averages y=50,60,...,540.  Its noise
    # scalar is then averaged across every reported x column, while maximum
    # bias uses x=50..1995 only.  MATLAB's default nanstd uses N-1 (ddof=1).
    averaging_rows = (
        (ref_y >= 50)
        & (ref_y <= 540)
        & (np.mod(np.rint(ref_y - 50).astype(int), 10) == 0)
    )
    return {
        "metric_family": "official_sample14_lagrangian_truth",
        "truth_level": str(metadata["truth_level"]),
        "official_region_px": {"x": [50, 1995], "y": [50, 545]},
        "official_planned_point_count": int(official_region.sum()),
        "displacement_u": u_metrics,
        "strain_exx": exx_metrics,
        "displacement_u_line": _official_line_cut_metrics(
            ref_x,
            np.asarray(raw["u"], float),
            u_truth,
            averaging_rows,
            (50.0, 1995.0),
            standard_deviation_ddof=1,
        ),
        "strain_exx_line": _official_line_cut_metrics(
            ref_x,
            np.asarray(raw["exx"], float),
            exx_truth,
            averaging_rows,
            (50.0, 1995.0),
            standard_deviation_ddof=1,
        ),
    }


def score_sample15(
    raw: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    truth: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    ref_x = np.asarray(raw["ref_x"], float)
    ref_y = np.asarray(raw["ref_y"], float)
    v_truth = np.interp(ref_y, truth["y_px"], truth["v_px"])
    eyy_truth = np.interp(ref_y, truth["y_px"], truth["eyy"])
    official_region = (ref_x >= 50) & (ref_x <= 1925) & (ref_y >= 50) & (ref_y <= 940)
    v_metrics = error_metrics(raw["v"], v_truth, official_region)
    eyy_metrics = error_metrics(raw["eyy"], eyy_truth, official_region)
    v = np.asarray(raw["v"], float)
    eyy = np.asarray(raw["eyy"], float)
    v_valid = official_region & np.isfinite(v) & np.isfinite(v_truth)
    eyy_valid = official_region & np.isfinite(eyy) & np.isfinite(eyy_truth)
    planned_n = int(official_region.sum())
    # Sample15_MAIN.m decimates the 1-px commanded array to 5-px spacing
    # before Sample15_rmse.m computes the full strain range used by the 10%
    # threshold.
    truth_y = np.asarray(truth["y_px"], dtype=np.float64)
    decimated_truth = np.isclose(np.mod(truth_y, 5.0), 0.0)
    strain_range = float(
        np.max(np.asarray(truth["eyy"])[decimated_truth])
        - np.min(np.asarray(truth["eyy"])[decimated_truth])
    )
    # Official line-cut averaging uses every other 5-pixel x column, i.e.
    # x=50,60,...,1930.  Noise averages all reported y lines, whereas the
    # max-bias y range is 50..945.  Sample15_LineCut.m explicitly requests
    # normalization by N (ddof=0).
    averaging_columns = (
        (ref_x >= 50)
        & (ref_x <= 1930)
        & (np.mod(np.rint(ref_x - 50).astype(int), 10) == 0)
    )
    return {
        "metric_family": "official_sample15_lagrangian_truth",
        "truth_k": int(metadata["truth_k"]),
        "paper_primary_case": bool(metadata.get("paper_primary_case", False)),
        "official_rmse_region_px": {"x": [50, 1925], "y": [50, 940]},
        "official_planned_point_count": planned_n,
        "displacement_v": v_metrics,
        "strain_eyy": eyy_metrics,
        "displacement_v_line": _official_line_cut_metrics(
            ref_y,
            v,
            v_truth,
            averaging_columns,
            (50.0, 945.0),
            standard_deviation_ddof=0,
        ),
        "strain_eyy_line": _official_line_cut_metrics(
            ref_y,
            eyy,
            eyy_truth,
            averaging_columns,
            (50.0, 945.0),
            standard_deviation_ddof=0,
        ),
        "displacement_within_0_05_px": {
            "within_point_count": int((v_valid & (np.abs(v - v_truth) <= 0.05)).sum()),
            "planned_point_count": planned_n,
            "percent": (
                100.0 * int((v_valid & (np.abs(v - v_truth) <= 0.05)).sum()) / planned_n
                if planned_n
                else 0.0
            ),
            "failed_points_count_as_outside": True,
        },
        "strain_within_10_percent_full_range": {
            "threshold_strain": 0.10 * strain_range,
            "full_truth_range_strain": strain_range,
            "within_point_count": int(
                (eyy_valid & (np.abs(eyy - eyy_truth) <= 0.10 * strain_range)).sum()
            ),
            "planned_point_count": planned_n,
            "percent": (
                100.0
                * int((eyy_valid & (np.abs(eyy - eyy_truth) <= 0.10 * strain_range)).sum())
                / planned_n
                if planned_n
                else 0.0
            ),
            "failed_points_count_as_outside": True,
        },
    }


def score_frame(
    raw: Mapping[str, np.ndarray] | None,
    metadata: Mapping[str, Any],
    truths: Mapping[str, Any],
    subset_size: int,
) -> dict[str, Any]:
    if raw is None:
        return {
            "execution_status": "failed",
            "quantitatively_scored": bool(metadata.get("quantitatively_scored", False)),
            "diagnostics": None,
            "score": None,
        }
    diagnostics = _base_diagnostics(raw)
    score: dict[str, Any] | None = None
    if metadata.get("quantitatively_scored"):
        kind = str(metadata["set_kind"])
        set_name = str(metadata["set_name"])
        if set_name == "sample16":
            score = score_sample16(raw, metadata, subset_size)
        elif set_name == "sample11b":
            score = score_sample11b_triangle(raw, metadata)
        elif kind == "uniform":
            score = score_uniform(raw, metadata)
        elif kind == "rotation":
            score = score_rotation(raw, metadata)
        elif kind == "step":
            score = score_step(raw, metadata, subset_size)
        elif kind == "sample14":
            level = str(metadata["truth_level"])
            truth_field = (
                truths["sample14_matlab_l5"]
                if level == "L5"
                else truths["sample14"][level]
            )
            score = score_sample14(raw, metadata, truth_field)
            score["truth_source_precision"] = (
                "official distributed MATLAB high-precision L5 command, cross-checked against "
                "the official Sample14_EulerCorrected workbook"
                if level == "L5"
                else "official Sample14_EulerCorrected workbook"
            )
        elif kind == "sample15":
            score = score_sample15(raw, metadata, truths["sample15"][int(metadata["truth_k"])])
        else:
            raise ValueError(f"unsupported quantitative set kind: {kind}")
    return {
        "execution_status": "success",
        "quantitatively_scored": bool(metadata.get("quantitatively_scored", False)),
        "diagnostics": diagnostics,
        "score": score,
    }


def _nan_column_reduce(values: np.ndarray, axis: int, reducer: Any) -> np.ndarray:
    values = np.asarray(values, float)
    populated = np.any(~np.isnan(values), axis=axis)
    result = np.full(populated.shape, np.nan)
    if np.any(populated):
        selected = values[:, populated] if axis == 0 else values[populated, :]
        result[populated] = reducer(selected, axis=axis)
    return result


def make_profiles(raw: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Return compact row/column median profiles for every successful TIFF."""

    ref_x = np.asarray(raw["ref_x"], float)
    ref_y = np.asarray(raw["ref_y"], float)
    output: dict[str, Any] = {}
    for axis_name, coordinate, reduction_axis in (
        ("by_x", ref_x, 0),
        ("by_y", ref_y, 1),
    ):
        if reduction_axis == 0:
            coord = _nan_column_reduce(coordinate, 0, np.nanmedian)
        else:
            coord = _nan_column_reduce(coordinate, 1, np.nanmedian)
        profile: dict[str, Any] = {"coordinate_px": [_finite_or_none(v) for v in coord]}
        for field in ("u", "v", "exx", "eyy", "exy", "correlation"):
            reduced = _nan_column_reduce(np.asarray(raw[field], float), reduction_axis, np.nanmedian)
            profile[f"median_{field}"] = [_finite_or_none(v) for v in reduced]
        output[axis_name] = profile
    return output


def _quadratic_peaks(
    x: np.ndarray,
    data: np.ndarray,
    min_height: float,
    min_distance_points: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, float)
    data = np.asarray(data, float)
    finite = np.isfinite(data)
    if finite.sum() < 20:
        return np.array([]), np.array([])
    filled = np.interp(x, x[finite], data[finite])
    smooth = np.convolve(filled, np.ones(5) / 5.0, mode="same")
    high, _ = find_peaks(smooth, height=min_height, distance=min_distance_points)
    low, _ = find_peaks(-smooth, height=min_height, distance=min_distance_points)
    locations = np.sort(np.concatenate([high, low]))
    locations = locations[(x[locations] > 345) & (x[locations] < 2010)]
    peak_x: list[float] = []
    peak_value: list[float] = []
    for location in locations:
        if location < 5 or location + 5 >= x.size:
            continue
        xs = x[location - 5 : location + 6]
        ys = filled[location - 5 : location + 6]
        coefficients = np.polyfit(xs, ys, 2)
        if abs(coefficients[0]) < 1e-15:
            continue
        xp = -coefficients[1] / (2.0 * coefficients[0])
        peak_x.append(float(xp))
        peak_value.append(float(np.polyval(coefficients, xp)))
    return np.asarray(peak_x), np.asarray(peak_value)


def _largest_real_root_in_range(coefficients: np.ndarray, lower: float, upper: float) -> float | None:
    roots = np.roots(coefficients)
    valid = [float(root.real) for root in roots if abs(root.imag) < 1e-8 and lower <= root.real <= upper]
    return max(valid) if valid else None


def sample14_spatial_resolution(
    raw: Mapping[str, np.ndarray],
    truth: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Estimate attenuation without asserting validated spatial resolution.

    The paper's Table 6 and the distributed MATLAB implementation disagree
    on the Code A regression.
    This discrepancy remains unresolved. The estimates are diagnostic and
    do not define SHINARI acceptance thresholds.
    """

    x_truth = np.asarray(truth["x_px"], float)
    u_truth = np.asarray(truth["u_px"], float)
    exx_truth = np.asarray(truth["exx"], float)
    ref_x = np.asarray(raw["ref_x"], float)
    u = np.asarray(raw["u"], float)
    exx = np.asarray(raw["exx"], float)
    x_measured = _nan_column_reduce(ref_x, 0, np.nanmedian)
    u_mean = _nan_column_reduce(u, 0, np.nanmean)
    exx_mean = _nan_column_reduce(exx, 0, np.nanmean)
    valid_u = np.isfinite(x_measured) & np.isfinite(u_mean)
    valid_exx = np.isfinite(x_measured) & np.isfinite(exx_mean)
    if valid_u.sum() < 20 or valid_exx.sum() < 20:
        return {
            "method": "official Sample14_Attenuation.m peak/polynomial procedure (profile averaged over all grid rows)",
            "validation_status": "unverified_official_implementation_disagreement",
            "publication_eligible": False,
            "displacement_95_percent_resolution_px": None,
            "strain_90_percent_resolution_px": None,
            "reason": "insufficient finite line-profile points",
        }
    measured_u = np.interp(x_truth, x_measured[valid_u], u_mean[valid_u])
    measured_exx = np.interp(x_truth, x_measured[valid_exx], exx_mean[valid_exx])
    command_x, command_u_peaks = _quadratic_peaks(x_truth, u_truth, 0.03)
    _, command_exx_peaks = _quadratic_peaks(x_truth, exx_truth, 0.001)
    measured_u_x, measured_u_peaks = _quadratic_peaks(x_truth, measured_u, 0.03)
    measured_exx_x, measured_exx_peaks = _quadratic_peaks(x_truth, measured_exx, 0.001)
    if command_x.size < 4:
        raise ValueError("official Sample14 L5 truth has too few detected displacement peaks")
    periods = 2.0 * np.diff(command_x)
    frequency_x = command_x[:-1] + 0.5 * np.diff(command_x)
    frequency_fit = np.polyfit(frequency_x, 1.0 / periods, 1)

    def calculate(
        measured_x: np.ndarray,
        measured_peaks: np.ndarray,
        commanded_peaks: np.ndarray,
        cutoff_percent: float,
    ) -> tuple[float | None, int]:
        count = min(measured_peaks.size, commanded_peaks.size)
        if count < 4:
            return None, count
        percent = np.abs(measured_peaks[:count] / commanded_peaks[:count]) * 100.0
        polynomial = np.polyfit(measured_x[:count], percent, 3)
        polynomial[-1] -= cutoff_percent
        root = _largest_real_root_in_range(polynomial, float(x_truth.min()), 1980.0)
        if root is None:
            return None, count
        frequency = float(np.polyval(frequency_fit, root))
        return ((1.0 / frequency) if frequency > 0 else None), count

    displacement, n_u = calculate(measured_u_x, measured_u_peaks, command_u_peaks, 95.0)
    strain, n_exx = calculate(measured_exx_x, measured_exx_peaks, command_exx_peaks, 90.0)
    return {
        "method": "official Sample14_Attenuation.m peak/polynomial procedure (profile averaged over all grid rows)",
        "validation_status": "unverified_official_implementation_disagreement",
        "publication_eligible": False,
        "official_code_a_reference_disagreement": {
            "paper_table6_labview_px": {"displacement_95_percent": 716.0, "strain_90_percent": 410.0},
            "resolution": "unresolved; these reference results do not define SHINARI pass/fail thresholds",
        },
        "displacement_cutoff_percent": 95.0,
        "strain_cutoff_percent": 90.0,
        "displacement_peak_count": n_u,
        "strain_peak_count": n_exx,
        "displacement_95_percent_resolution_px": displacement,
        "strain_90_percent_resolution_px": strain,
    }


def participant_band_for(metadata: Mapping[str, Any], protocol: Mapping[str, Any]) -> dict[str, Any] | None:
    bands = protocol["published_participant_bands"]
    if metadata.get("set_name") == "sample14" and metadata.get("truth_level") == "L5":
        return dict(bands["sample14_l5"])
    if metadata.get("set_name") == "sample15" and int(metadata.get("truth_k", -1)) == 250:
        return dict(bands["sample15_k250"])
    return None


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return _finite_or_none(float(value))
    return value
