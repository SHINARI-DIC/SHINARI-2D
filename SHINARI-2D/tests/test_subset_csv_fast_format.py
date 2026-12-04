"""Byte identity of the faster subset CSV rows against the v1.11.1 writers.

``_V1111SubsetWriters`` below holds the three subset CSV writers exactly as
released in v1.11.1 (docstrings removed). They formatted each value with
``f"{value:.8f}"`` and wrote every row through ``csv.writer``. The current
writers must produce the same bytes for float16/32/64 values, special values
and every other dtype, including the header, CRLF and cp932 text.
"""
from __future__ import annotations

import csv
import math
import struct
from pathlib import Path
from typing import List, Optional

import numpy as np
import pytest

from src.core.dic_engine import DICResult
from src.core.io_handler import (
    ResultExporter, _SubsetCsvRowWriter, _atomic_write_file_set,
    _flush_and_sync, logger,
)
from src.i18n import tr


class _V1111SubsetWriters(ResultExporter):
    """Reference copy of the v1.11.1 subset CSV writers."""

    def to_subset_components_csv(
        self,
        results: List[DICResult],
        components,
        filename: str = "dic_results_subset_components.csv",
        movie_base_frame: int = 1,
        movie_frame_step: int = 1,
        movie_total_frame: Optional[int] = None,
        type_label: str = "工学ひずみ",
        first_rel_idx: int = 1,
        export_state: str = "raw",
        strain_measure: str = "engineering",
    ) -> Path:
        requested = set(components)
        if not requested or requested.difference(self.SUBSET_COMPONENTS):
            raise ValueError("Select one or more supported subset CSV components")
        ordered = tuple(key for key in self.SUBSET_COMPONENTS if key in requested)
        if export_state not in ("raw", "corrected", "filtered", "temporal_estimate"):
            raise ValueError("Unsupported subset CSV export state")
        if not results:
            raise ValueError(tr("解析結果がありません。解析を完了してから書き出してください。"))
        rows, cols = results[0].exx.shape
        n_subsets = rows * cols
        has_strain = any(key in self.SUBSET_STRAIN_COMPONENTS for key in ordered)
        if type_label == "工学ひずみ" and not has_strain:
            type_label = ("変位" if requested <= {"u", "v"} else
                          "相関係数" if requested == {"correlation"} else "成分選択")
        unit = ("pixel" if requested <= {"u", "v"} else
                "strain" if requested <= set(self.SUBSET_STRAIN_COMPONENTS) else "mixed")
        names = dict(zip(self.SUBSET_COMPONENTS, (
            "u(pixel)", "v(pixel)", "縦ひずみ成分εx", "縦ひずみ成分εy",
            "せん断ひずみ成分εxy", "主ひずみε1", "主ひずみε2",
            "最大せん断ひずみγ1", "ひずみ方向φ", "相関係数",
        )))
        units = {key: ("pixel" if key in ("u", "v") else
                       "rad" if key == "theta_p" else
                       "1" if key == "correlation" else "strain") for key in ordered}
        if movie_total_frame is None:
            movie_total_frame = movie_base_frame + (len(results) - 1 + first_rel_idx) * movie_frame_step
        header = ["Serial No", "Strain Frame", "Movie Frame"]
        header += [f"{names[key]}[行={row};列={col}]"
                   for row in range(rows) for col in range(cols) for key in ordered]
        out_path = self._out / filename

        def write(temp_path: Path) -> None:
            with temp_path.open("w", encoding="cp932", errors="replace", newline="") as stream:
                stream.write("SHINARI-2D-SUBSET-CSV\r\n")
                stream.write("Version,1.4.0.0\r\n")
                stream.write(f"Type,{type_label}\r\nUnit,{unit}\r\n")
                stream.write(f"Movie Total Frame,{movie_total_frame}\r\n")
                stream.write(f"Movie Base Frame,{movie_base_frame}\r\nSubset Count,{n_subsets}\r\n")
                stream.write(f"Components,{';'.join(ordered)}\r\nExport State,{export_state}\r\n")
                stream.write("Component Units," + ";".join(f"{key}={units[key]}" for key in ordered) + "\r\n")
                if has_strain:
                    stream.write(f"Strain Measure,{strain_measure}\r\n")
                stream.write("\r\n")
                writer = csv.writer(stream, lineterminator="\r\n")
                writer.writerow(header)
                reference_frame = movie_base_frame if first_rel_idx != 0 else 0
                writer.writerow(["1", "1", str(reference_frame)] + [
                    "nan" if key == "correlation" else "0.00000000"
                    for _ in range(n_subsets) for key in ordered])
                for index, result in enumerate(results):
                    # Reuse the exact historical strain arithmetic, including rad phi.
                    strain = self._subset_strain_block(result).reshape(n_subsets, 7) if has_strain else None
                    fields = []
                    for key in ordered:
                        if key in self.SUBSET_STRAIN_COMPONENTS:
                            fields.append(strain[:, self.SUBSET_STRAIN_COMPONENTS.index(key)])
                        else:
                            fields.append(np.asarray(getattr(result, key)).ravel())
                    values = np.column_stack(fields).ravel()
                    movie_frame = movie_base_frame + (index + first_rel_idx) * movie_frame_step
                    writer.writerow([str(index + 2), str(index + 2), str(movie_frame)]
                                    + [f"{value:.8f}" for value in values])
                _flush_and_sync(stream)
        _atomic_write_file_set([(out_path, write)])
        return out_path

    def to_subset_strain_csv(
        self,
        results: List[DICResult],
        filename: str = "dic_results_subset_strain.csv",
        movie_base_frame: int = 1,
        movie_frame_step: int = 1,
        movie_total_frame: Optional[int] = None,
        type_label: str = "工学ひずみ",
        version: str = "1.3.6.0",
        first_rel_idx: int = 1,
    ) -> Path:
        if not results:
            raise ValueError(tr("解析結果がありません。解析を完了してから書き出してください。"))

        out_path = self._out / filename
        rows, cols = results[0].exx.shape
        n_subsets = rows * cols
        # results[i] corresponds to source video frame
        # movie_base_frame + (i + first_rel_idx)*step.
        # first_rel_idx=1 excludes the first selected frame used as reference.
        # first_rel_idx=0 includes that frame when a custom reference is used.
        if movie_total_frame is None:
            movie_total_frame = (
                movie_base_frame + (len(results) - 1 + first_rel_idx) * movie_frame_step
            )

        # Build column names (7 columns per subset, expanded across N subsets)
        suffix_per_subset = (
            "縦ひずみ成分εx",
            "縦ひずみ成分εy",
            "せん断ひずみ成分εxy",
            "主ひずみε1",
            "主ひずみε2",
            "最大せん断ひずみγ1",
            "ひずみ方向φ",
        )
        header_cols: List[str] = ["Serial No", "Strain Frame", "Movie Frame"]
        for row in range(rows):
            for col in range(cols):
                for s in suffix_per_subset:
                    header_cols.append(f"{s}[行={row};列={col}]")

        def _write_staged_csv(temp_path: Path) -> None:
            # Characters unavailable in cp932 are replaced with "?".
            with temp_path.open(
                "w", encoding="cp932", errors="replace", newline=""
            ) as f:
                # Meta header (CRLF written explicitly)
                f.write("SHINARI-2D-SUBSET-CSV\r\n")
                f.write(f"Version,{version}\r\n")
                f.write(f"Type,{type_label}\r\n")
                f.write("Unit,strain\r\n")
                f.write(f"Movie Total Frame,{movie_total_frame}\r\n")
                f.write(f"Movie Base Frame,{movie_base_frame}\r\n")
                f.write(f"Subset Count,{n_subsets}\r\n")
                f.write("\r\n")

                writer = csv.writer(f, lineterminator="\r\n")
                writer.writerow(header_cols)

                # Row 1: reference frame (all zero). A custom reference does
                # not correspond to any single source-movie frame, so 0 is an
                # explicit synthetic sentinel.
                reference_movie_frame = (
                    movie_base_frame if first_rel_idx != 0 else 0
                )
                ref_row: List[str] = ["1", "1", str(reference_movie_frame)]
                ref_row.extend(["0.00000000"] * (7 * n_subsets))
                writer.writerow(ref_row)

                # Row 2 onward: write out results in order.
                for i, r in enumerate(results):
                    serial = i + 2
                    strain_frame = i + 2
                    movie_frame = (
                        movie_base_frame
                        + (i + first_rel_idx) * movie_frame_step
                    )
                    vec = self._subset_strain_block(r)
                    row = [str(serial), str(strain_frame), str(movie_frame)]
                    row.extend(f"{x:.8f}" for x in vec)
                    writer.writerow(row)
                _flush_and_sync(f)

        _atomic_write_file_set([(out_path, _write_staged_csv)])

        logger.info(
            "Subset strain CSV saved: %s (subset=%d, frames=%d, type=%s)",
            out_path, n_subsets, len(results) + 1, type_label,
        )
        return out_path

    def to_subset_displacement_csv(
        self,
        results: List[DICResult],
        filename: str = "dic_results_subset_displacement.csv",
        movie_base_frame: int = 1,
        movie_frame_step: int = 1,
        movie_total_frame: Optional[int] = None,
        type_label: str = "変位",
        version: str = "1.3.6.0",
        first_rel_idx: int = 1,
    ) -> Path:
        if not results:
            raise ValueError(tr("解析結果がありません。解析を完了してから書き出してください。"))

        out_path = self._out / filename
        rows, cols = results[0].u.shape
        n_subsets = rows * cols
        # results[i] -> source video frame movie_base_frame + (i + first_rel_idx)*step
        # Use the same reference-frame convention as the strain exporter.
        if movie_total_frame is None:
            movie_total_frame = (
                movie_base_frame + (len(results) - 1 + first_rel_idx) * movie_frame_step
            )

        # Alternate 2 columns (u, v) per subset
        header_cols: List[str] = ["Serial No", "Strain Frame", "Movie Frame"]
        for row in range(rows):
            for col in range(cols):
                header_cols.append(f"u(pixel)[行={row};列={col}]")
                header_cols.append(f"v(pixel)[行={row};列={col}]")

        def _write_staged_displacement_csv(temp_path: Path) -> None:
            with temp_path.open(
                "w", encoding="cp932", errors="replace", newline=""
            ) as f:
                f.write("SHINARI-2D-SUBSET-CSV\r\n")
                f.write(f"Version,{version}\r\n")
                f.write(f"Type,{type_label}\r\n")
                f.write("Unit,pixel\r\n")
                f.write(f"Movie Total Frame,{movie_total_frame}\r\n")
                f.write(f"Movie Base Frame,{movie_base_frame}\r\n")
                f.write(f"Subset Count,{n_subsets}\r\n")
                f.write("\r\n")

                writer = csv.writer(f, lineterminator="\r\n")
                writer.writerow(header_cols)

                # A custom/averaged reference is synthetic with respect to the
                # analysis movie; keep it distinct from results[0].
                reference_movie_frame = (
                    movie_base_frame if first_rel_idx != 0 else 0
                )
                ref_row: List[str] = ["1", "1", str(reference_movie_frame)]
                ref_row.extend(["0.00000000"] * (2 * n_subsets))
                writer.writerow(ref_row)

                # Row 2 onward: expand each frame's (u, v) across subsets.
                for i, r in enumerate(results):
                    serial = i + 2
                    strain_frame = i + 2
                    movie_frame = (
                        movie_base_frame
                        + (i + first_rel_idx) * movie_frame_step
                    )
                    u_flat = r.u.ravel()
                    v_flat = r.v.ravel()
                    # Interleaved array u, v, u, v, ...
                    interleaved = np.empty(2 * n_subsets, dtype=np.float64)
                    interleaved[0::2] = u_flat
                    interleaved[1::2] = v_flat
                    row = [str(serial), str(strain_frame), str(movie_frame)]
                    row.extend(f"{x:.8f}" for x in interleaved)
                    writer.writerow(row)
                _flush_and_sync(f)

        _atomic_write_file_set([(out_path, _write_staged_displacement_csv)])

        logger.info(
            "Subset displacement CSV saved: %s (subset=%d, frames=%d)",
            out_path, n_subsets, len(results) + 1,
        )
        return out_path


ORDER = ResultExporter.SUBSET_COMPONENTS
STRAINS = ResultExporter.SUBSET_STRAIN_COMPONENTS
_NEGATIVE_NAN = struct.unpack("<d", struct.pack("<Q", 0xFFF8000000000000))[0]

# Special values, rounding boundaries at the eighth decimal, exact binary ties,
# integers, and the extremes of float16/32/64.
SPECIAL = [
    math.nan, _NEGATIVE_NAN, math.inf, -math.inf, 0.0, -0.0,
    1e300, -1e300, 1.7976931348623157e308, -1.7976931348623157e308,
    5e-324, -5e-324, 2.2250738585072014e-308,
    1e-9, 4.9999999e-9, 5e-9, 5.0000001e-9, 1.5e-8, 2.5e-8, -2.5e-8,
    0.123456785, 0.123456775, 0.12345678499999999, 0.12345678500000001,
    -0.123456785, 0.001953125, 0.0009765625, 2.0 ** -27, 0.125, 0.5,
    1.0, -7.0, 42.0, 1e15, 2.0 ** 53, 2.0 ** 53 + 2, 123456789.123456785,
    99999999.999999995, 3.4028234663852886e38, 1.401298464324817e-45,
    1.1754943508222875e-38, 65504.0, 6.103515625e-05, 5.960464477539063e-08,
]


def _boundary_values() -> np.ndarray:
    ties = np.arange(-2000, 2000) * 1e-8 + 5e-9
    return np.concatenate([
        ties, np.nextafter(ties, np.inf), np.nextafter(ties, -np.inf),
        np.arange(512) / 512.0, (np.arange(512) + 0.5) / 2 ** 20,
        np.arange(-300, 301, dtype=np.float64),
    ])


def _random_values(count=20000, seed=7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 10.0 ** rng.uniform(-12, 12, count) * rng.choice([-1.0, 1.0], count)


def _value_set(dtype) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        return np.concatenate([
            np.array(SPECIAL), _boundary_values(), _random_values(),
        ]).astype(dtype)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_numpy_scalars_and_tolist_floats_format_identically(dtype):
    values = _value_set(dtype)
    numbers = values.tolist()
    assert all(type(number) is float for number in numbers)
    for scalar, number in zip(values, numbers):
        text = f"{scalar:.8f}"
        assert text == format(scalar, ".8f") == "%.8f" % number == format(number, ".8f")
    joined = ",".join(f"{scalar:.8f}" for scalar in values)
    assert ",".join(["%.8f"] * values.size) % tuple(numbers) == joined
    assert {"nan", "inf", "-inf", "-0.00000000"} <= set(joined.split(","))


def _rows_via_csv_writer(path: Path, rows) -> bytes:
    with path.open("w", encoding="cp932", errors="replace", newline="") as stream:
        stream.write("ヘッダー,Type\r\n")
        writer = csv.writer(stream, lineterminator="\r\n")
        for prefix, values in rows:
            writer.writerow(prefix + [f"{value:.8f}" for value in values])
        _flush_and_sync(stream)
    return path.read_bytes()


def _rows_via_row_writer(path: Path, rows) -> bytes:
    with path.open("w", encoding="cp932", errors="replace", newline="") as stream:
        stream.write("ヘッダー,Type\r\n")
        writer = _SubsetCsvRowWriter(stream)
        for prefix, values in rows:
            writer.write(list(prefix), values)
        _flush_and_sync(stream)
    return path.read_bytes()


def _row_set(values):
    # Same and different widths, a reversed (strided) view and an empty row.
    return [(["2", "2", "3"], values), (["3", "3", "-5"], values[::-1]),
            (["4", "4", "7"], values[:7]), (["5", "5", "9"], values[:0]),
            (["6", "6", "11"], values)]


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_float_rows_match_csv_writer_bytes(tmp_path, dtype):
    rows = _row_set(_value_set(dtype))
    expected = _rows_via_csv_writer(tmp_path / "old.csv", rows)
    assert _rows_via_row_writer(tmp_path / "new.csv", rows) == expected
    assert b"-0.00000000" in expected and b",nan," in expected


def test_float_rows_do_not_pass_through_csv_writer(tmp_path, monkeypatch):
    import src.core.io_handler as io_handler

    rows = _row_set(_value_set(np.float64))
    expected = _rows_via_csv_writer(tmp_path / "old.csv", rows)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("float rows must be formatted in one operation")

    monkeypatch.setattr(io_handler.csv, "writer", forbidden)
    assert _rows_via_row_writer(tmp_path / "new.csv", rows) == expected


@pytest.mark.parametrize("dtype", ["int8", "int64", "uint16", "bool", ">f8", ">f4", "complex128"])
def test_other_dtypes_keep_the_historical_expression(tmp_path, dtype):
    with np.errstate(over="ignore", invalid="ignore"):
        source = np.array(SPECIAL[2:] + list(range(-40, 40)))
        values = (source.astype(np.float64) * (1 + 1j) if dtype == "complex128"
                  else np.nan_to_num(source, posinf=1e30, neginf=-1e30).astype(dtype))
    rows = _row_set(values)
    expected = _rows_via_csv_writer(tmp_path / "old.csv", rows)
    assert _rows_via_row_writer(tmp_path / "new.csv", rows) == expected


@pytest.mark.parametrize("prefix", [["a,b", "1", "2"], ['q"t', "1", "2"],
                                    ["x\ny", "1", "2"], ["行", "1", "2"]])
def test_quoted_or_non_ascii_prefix_keeps_csv_writer_bytes(tmp_path, prefix):
    rows = [(prefix, _value_set(np.float32)[:200]), (["7", "7", "8"], np.arange(5.0))]
    expected = _rows_via_csv_writer(tmp_path / "old.csv", rows)
    assert _rows_via_row_writer(tmp_path / "new.csv", rows) == expected


def test_values_with_more_dimensions_fail_as_before(tmp_path):
    values = np.zeros((2, 2))
    with pytest.raises(TypeError):
        [f"{value:.8f}" for value in values]
    with (tmp_path / "x.csv").open("w", encoding="cp932", newline="") as stream:
        with pytest.raises(TypeError):
            _SubsetCsvRowWriter(stream).write(["2", "2", "2"], values)


def _special_results(dtype, frames=3, shape=(6, 9), seed=3):
    rng = np.random.default_rng(seed)
    specials = np.array(SPECIAL)
    yy, xx = np.indices(shape, dtype=np.float64)

    def field(scale, roll):
        values = rng.normal(0.0, scale, shape)
        flat = values.reshape(-1)
        count = min(flat.size, specials.size)
        flat[:count] = np.roll(specials, roll)[:count]
        with np.errstate(over="ignore", invalid="ignore"):
            return values.astype(dtype)

    results = []
    for frame in range(frames):
        u, v = field(2.0, frame), field(1.0, 5 + frame)
        results.append(DICResult(
            displacements=np.stack([u, v], axis=-1), correlation=field(0.3, 11 + frame),
            exx=field(0.01, 17 + frame), eyy=field(0.02, 23 + frame), exy=field(0.005, 29 + frame),
            grid_x=xx * 5 + 20, grid_y=yy * 5 + 20, backend="OpenCV/ICGN",
        ))
    return results


_MAPPINGS = [dict(), dict(first_rel_idx=0, movie_base_frame=7),
             dict(movie_frame_step=2, movie_base_frame=11, movie_total_frame=99)]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mapping", _MAPPINGS)
@pytest.mark.parametrize("selected", [ORDER, ("u", "v"), STRAINS, ("correlation",),
                                      ("u", "exx", "theta_p", "correlation")])
def test_component_csv_bytes_match_v1111(tmp_path, dtype, mapping, selected):
    results = _special_results(dtype)
    legacy = _V1111SubsetWriters(str(tmp_path / "old"))
    current = ResultExporter(str(tmp_path / "new"))
    options = dict(mapping, export_state="corrected", strain_measure="green_lagrange")
    with np.errstate(all="ignore"):
        old = legacy.to_subset_components_csv(results, selected, **options)
        new = current.to_subset_components_csv(results, selected, **options)
    assert new.read_bytes() == old.read_bytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mapping", _MAPPINGS + [dict(type_label="Green–Lagrange ひずみ")])
@pytest.mark.parametrize("kind", ["strain", "displacement"])
def test_legacy_layout_bytes_match_v1111(tmp_path, dtype, mapping, kind):
    results = _special_results(dtype)
    legacy = _V1111SubsetWriters(str(tmp_path / "old"))
    current = ResultExporter(str(tmp_path / "new"))
    name = f"to_subset_{kind}_csv"
    with np.errstate(all="ignore"):
        old = getattr(legacy, name)(results, **mapping)
        new = getattr(current, name)(results, **mapping)
    assert new.read_bytes() == old.read_bytes()


def test_production_width_rows_match_v1111(tmp_path):
    """89 x 219 subsets with all ten components: 194,910 values per row."""
    rng = np.random.default_rng(11)
    shape = (89, 219)
    results = []
    for frame in range(2):
        u = rng.normal(0, 0.5, shape).astype(np.float32)
        v = rng.normal(0, 0.5, shape).astype(np.float32)
        u[::17, ::13] = np.nan
        strain = [rng.normal(0, 0.01, shape) for _ in range(3)]
        results.append(DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=rng.uniform(0.5, 1.0, shape).astype(np.float32),
            exx=strain[0], eyy=strain[1], exy=strain[2],
            grid_x=np.zeros(shape), grid_y=np.zeros(shape), backend="OpenCV/ICGN",
        ))
    old = _V1111SubsetWriters(str(tmp_path / "old")).to_subset_components_csv(results, ORDER)
    new = ResultExporter(str(tmp_path / "new")).to_subset_components_csv(results, ORDER)
    assert new.read_bytes() == old.read_bytes()
