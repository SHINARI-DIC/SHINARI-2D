"""Test strain and displacement export in the per-subset time-series CSV layout.

Constructed DICResult values exercise metadata, columns, frame numbering,
reference rows, selected numerical values, encoding, and write-failure handling.
"""

import math

import numpy as np
import pytest

from src.core.dic_engine import DICResult
from src.core.io_handler import ResultExporter


def _make_result(exx, eyy, exy, u=None, v=None):
    exx = np.asarray(exx, dtype=np.float32)
    eyy = np.asarray(eyy, dtype=np.float32)
    exy = np.asarray(exy, dtype=np.float32)
    shape = exx.shape
    u_arr = np.asarray(u, dtype=np.float32) if u is not None else np.zeros(shape, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32) if v is not None else np.zeros(shape, dtype=np.float32)
    disp = np.stack([u_arr, v_arr], axis=-1)
    gx, gy = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    return DICResult(
        displacements=disp,
        correlation=np.ones(shape, dtype=np.float32),
        exx=exx, eyy=eyy, exy=exy,
        grid_x=gx.astype(np.float32), grid_y=gy.astype(np.float32),
        backend="test",
    )


def _read_lines(path) -> list:
    raw = path.read_bytes()
    text = raw.decode("cp932")
    return text.split("\r\n")


# ----------------------------------------------------------
# Metadata header
# ----------------------------------------------------------

class TestSubsetCsvHeader:
    def test_metadata_lines(self, tmp_path):
        r = _make_result(np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((2, 3)))
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_strain_csv([r, r], filename="out.csv")
        lines = _read_lines(path)

        assert lines[0] == "SHINARI-2D-SUBSET-CSV"
        assert lines[1] == "Version,1.3.6.0"
        assert lines[2] == "Type,工学ひずみ"
        assert lines[3] == "Unit,strain"
        assert lines[4] == "Movie Total Frame,3"
        assert lines[5] == "Movie Base Frame,1"
        assert lines[6] == "Subset Count,6"
        assert lines[7] == ""

    def test_custom_type_label(self, tmp_path):
        r = _make_result(np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)))
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_strain_csv([r], filename="out.csv", type_label="対数ひずみ")
        lines = _read_lines(path)
        assert lines[2] == "Type,対数ひずみ"

    def test_manual_describes_csv_identifier_and_current_layout(self, tmp_path):
        """The legacy exporter retains its layout; the manual describes current GUI output."""
        from src.gui.help_text import get_help

        r = _make_result(np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)))
        lines = _read_lines(
            ResultExporter(str(tmp_path)).to_subset_strain_csv([r], filename="out.csv"))
        for lang in ("ja", "en"):
            manual = get_help("detailed", lang)
            assert f"<code>{lines[0]}</code>" in manual
            assert lines[1] == "Version,1.3.6.0"
            assert "<code>Version,1.4.0.0</code>" in manual

    def test_custom_movie_base_and_step(self, tmp_path):
        r = _make_result(np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)))
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_strain_csv(
            [r, r, r], filename="out.csv",
            movie_base_frame=10, movie_frame_step=5,
        )
        lines = _read_lines(path)
        assert lines[4] == "Movie Total Frame,25"
        assert lines[5] == "Movie Base Frame,10"

    def test_custom_movie_total_frame_override(self, tmp_path):
        r = _make_result(np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)))
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_strain_csv(
            [r], filename="out.csv", movie_total_frame=8201,
        )
        lines = _read_lines(path)
        assert lines[4] == "Movie Total Frame,8201"


# ----------------------------------------------------------
# Column header row
# ----------------------------------------------------------

class TestSubsetCsvColumnHeader:
    def test_column_header_structure(self, tmp_path):
        r = _make_result(np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2)))
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_strain_csv([r], filename="out.csv")
        lines = _read_lines(path)
        header = lines[8].split(",")

        assert header[0] == "Serial No"
        assert header[1] == "Strain Frame"
        assert header[2] == "Movie Frame"
        assert header[3] == "縦ひずみ成分εx[行=0;列=0]"
        assert header[4] == "縦ひずみ成分εy[行=0;列=0]"
        assert header[5] == "せん断ひずみ成分εxy[行=0;列=0]"
        assert header[6] == "主ひずみε1[行=0;列=0]"
        assert header[7] == "主ひずみε2[行=0;列=0]"
        assert header[8] == "最大せん断ひずみγ1[行=0;列=0]"
        assert header[9] == "ひずみ方向φ[行=0;列=0]"
        assert header[10] == "縦ひずみ成分εx[行=0;列=1]"
        assert len(header) == 3 + 7 * 2


# ----------------------------------------------------------
# Data rows (reference + regular)
# ----------------------------------------------------------

class TestSubsetCsvDataRows:
    def test_reference_row_strain_values_are_zero(self, tmp_path):
        r = _make_result(
            np.array([[0.05, 0.02]]), np.array([[0.03, 0.01]]),
            np.array([[0.01, 0.0]]),
        )
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_strain_csv([r], filename="out.csv")
        lines = _read_lines(path)
        ref = lines[9].split(",")
        assert ref[0] == "1"
        assert ref[1] == "1"
        assert ref[2] == "1"
        for v in ref[3:]:
            assert v == "0.00000000"

    def test_movie_frame_first_rel_idx(self, tmp_path):
        """Movie Frame for result[i] = base + (i + first_rel_idx)*step.

        first_rel_idx=1 starts results after the reference frame;
        first_rel_idx=0 starts results at the selected base frame and marks
        the custom reference row with source frame 0.
        """
        r = _make_result(np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)))
        ex = ResultExporter(str(tmp_path))

        # Standard: base=2001, step=1 -> ref=2001, result[0]=2002, result[2]=2004
        p1 = ex.to_subset_strain_csv(
            [r, r, r], filename="std.csv",
            movie_base_frame=2001, movie_frame_step=1, first_rel_idx=1,
        )
        l1 = _read_lines(p1)
        assert l1[4] == "Movie Total Frame,2004"      # 2001 + (3-1+1)*1
        assert l1[9].split(",")[2] == "2001"          # reference row
        assert l1[10].split(",")[2] == "2002"         # result[0]
        assert l1[12].split(",")[2] == "2004"         # result[2]

        # Custom reference: base=2001, step=1 -> result[0]=2001.
        p0 = ex.to_subset_strain_csv(
            [r, r, r], filename="avg.csv",
            movie_base_frame=2001, movie_frame_step=1, first_rel_idx=0,
        )
        l0 = _read_lines(p0)
        assert l0[4] == "Movie Total Frame,2003"      # 2001 + (3-1+0)*1
        assert l0[9].split(",")[2] == "0"             # synthetic custom reference
        assert l0[10].split(",")[2] == "2001"         # result[0] = start frame
        assert l0[12].split(",")[2] == "2003"         # result[2]

        # Custom reference with step=5: result[1]=2001+5=2006.
        p2 = ex.to_subset_strain_csv(
            [r, r, r], filename="avg_step.csv",
            movie_base_frame=2001, movie_frame_step=5, first_rel_idx=0,
        )
        l2 = _read_lines(p2)
        assert l2[10].split(",")[2] == "2001"         # result[0]
        assert l2[11].split(",")[2] == "2006"         # result[1] = 2001 + 1*5

    def test_data_row_principal_strain_correctness(self, tmp_path):
        # Dimensionless tensor components: εx=0.05, εy=0.01, εxy=0.02
        # mean=0.03, diff=0.02, disc=sqrt(0.0008) ≈ 0.0282843
        # ε1 ≈ 0.0582843, ε2 ≈ 0.0017157, γ1 ≈ 0.0565685
        # φ = 0.5 * atan2(2*0.02, 0.04) = 0.5 * π/4 ≈ 0.3926991 rad
        r = _make_result(
            np.array([[0.05]]), np.array([[0.01]]), np.array([[0.02]]),
        )
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_strain_csv([r], filename="out.csv")
        lines = _read_lines(path)
        data = lines[10].split(",")
        assert data[0] == "2"
        assert data[1] == "2"
        assert data[2] == "2"
        cols = [float(v) for v in data[3:10]]
        assert math.isclose(cols[0], 0.05, abs_tol=1e-6)
        assert math.isclose(cols[1], 0.01, abs_tol=1e-6)
        assert math.isclose(cols[2], 0.02, abs_tol=1e-6)
        assert math.isclose(cols[3], 0.0582843, abs_tol=1e-5)
        assert math.isclose(cols[4], 0.0017157, abs_tol=1e-5)
        assert math.isclose(cols[5], 0.0565685, abs_tol=1e-5)
        assert math.isclose(cols[6], 0.3926991, abs_tol=1e-5)

    def test_reference_and_selected_result_row_prefixes(self, tmp_path):
        r = _make_result(np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)))
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_strain_csv([r] * 5, filename="out.csv")
        lines = _read_lines(path)
        assert lines[7] == ""
        assert lines[8].startswith("Serial No,")
        assert lines[9].startswith("1,1,1,")
        assert lines[10].startswith("2,2,2,")
        assert lines[14].startswith("6,6,6,")


# ----------------------------------------------------------
# Encoding & line endings
# ----------------------------------------------------------

class TestSubsetCsvEncoding:
    def test_cp932_content_and_crlf_separator(self, tmp_path):
        r = _make_result(np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)))
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_strain_csv([r], filename="out.csv")
        raw = path.read_bytes()
        assert b"\r\n" in raw
        text = raw.decode("cp932")
        assert "SHINARI-2D-SUBSET-CSV" in text
        eps_bytes = "ε".encode("cp932")
        assert eps_bytes in raw


# ----------------------------------------------------------
# Error handling
# ----------------------------------------------------------

class TestSubsetCsvErrors:
    def test_empty_results_raises(self, tmp_path):
        ex = ResultExporter(str(tmp_path))
        from src.i18n import tr

        with pytest.raises(ValueError) as raised:
            ex.to_subset_strain_csv([], filename="out.csv")
        assert str(raised.value) == tr(
            "解析結果がありません。解析を完了してから書き出してください。"
        )

    def test_mid_write_failure_preserves_existing_file_and_cleans_temp(
        self, tmp_path, monkeypatch,
    ):
        target = tmp_path / "out.csv"
        old_bytes = "既存のひずみ出力".encode("cp932")
        target.write_bytes(old_bytes)
        result = _make_result(
            np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)),
        )
        original = ResultExporter._subset_strain_block
        call_count = 0

        def _fail_on_second_result(value):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise OSError("injected subset strain write failure")
            return original(value)

        monkeypatch.setattr(
            ResultExporter,
            "_subset_strain_block",
            staticmethod(_fail_on_second_result),
        )
        ex = ResultExporter(str(tmp_path))

        with pytest.raises(OSError, match="injected subset strain write failure"):
            ex.to_subset_strain_csv([result, result], filename=target.name)

        assert target.read_bytes() == old_bytes
        assert not list(tmp_path.glob(".shinari-export-*"))


# ============================================================
# Displacement format (to_subset_displacement_csv)
# ============================================================

class TestSubsetCsvDisplacementHeader:
    def test_metadata_lines(self, tmp_path):
        r = _make_result(
            np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((2, 3)),
            u=np.zeros((2, 3)), v=np.zeros((2, 3)),
        )
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_displacement_csv([r, r], filename="out.csv")
        lines = _read_lines(path)

        assert lines[0] == "SHINARI-2D-SUBSET-CSV"
        assert lines[1] == "Version,1.3.6.0"
        # Differs from the strain variant
        assert lines[2] == "Type,変位"
        assert lines[3] == "Unit,pixel"
        assert lines[4] == "Movie Total Frame,3"
        assert lines[5] == "Movie Base Frame,1"
        assert lines[6] == "Subset Count,6"
        assert lines[7] == ""


class TestSubsetCsvDisplacementColumns:
    def test_column_header_uses_u_v_pixel_pattern(self, tmp_path):
        r = _make_result(
            np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2)),
            u=np.zeros((1, 2)), v=np.zeros((1, 2)),
        )
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_displacement_csv([r], filename="out.csv")
        header = _read_lines(path)[8].split(",")

        assert header[0] == "Serial No"
        assert header[1] == "Strain Frame"
        assert header[2] == "Movie Frame"
        # u/v for grid row 0, column 0
        assert header[3] == "u(pixel)[行=0;列=0]"
        assert header[4] == "v(pixel)[行=0;列=0]"
        # u/v for grid row 0, column 1
        assert header[5] == "u(pixel)[行=0;列=1]"
        assert header[6] == "v(pixel)[行=0;列=1]"
        # 2 subsets, so 3 + 2*2 columns
        assert len(header) == 3 + 2 * 2


class TestSubsetCsvDisplacementDataRows:
    def test_reference_row_displacements_are_zero(self, tmp_path):
        r = _make_result(
            np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2)),
            u=np.array([[0.5, -0.3]]), v=np.array([[0.1, 0.2]]),
        )
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_displacement_csv([r], filename="out.csv")
        ref = _read_lines(path)[9].split(",")
        assert ref[:3] == ["1", "1", "1"]
        for val in ref[3:]:
            assert val == "0.00000000"

    def test_custom_reference_movie_frame_does_not_duplicate_first_result(
            self, tmp_path):
        r = _make_result(
            np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)),
            u=np.zeros((1, 1)), v=np.zeros((1, 1)),
        )
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_displacement_csv(
            [r], filename="avg.csv", movie_base_frame=2001,
            first_rel_idx=0,
        )
        lines = _read_lines(path)
        assert lines[9].split(",")[2] == "0"
        assert lines[10].split(",")[2] == "2001"

    def test_uv_interleaved_in_data_row(self, tmp_path):
        # subset 1: u=0.5, v=0.1; subset 2: u=-0.3, v=0.2
        r = _make_result(
            np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2)),
            u=np.array([[0.5, -0.3]]), v=np.array([[0.1, 0.2]]),
        )
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_displacement_csv([r], filename="out.csv")
        data = _read_lines(path)[10].split(",")
        assert data[:3] == ["2", "2", "2"]
        # order: u1, v1, u2, v2
        assert math.isclose(float(data[3]),  0.5, abs_tol=1e-6)
        assert math.isclose(float(data[4]),  0.1, abs_tol=1e-6)
        assert math.isclose(float(data[5]), -0.3, abs_tol=1e-6)
        assert math.isclose(float(data[6]),  0.2, abs_tol=1e-6)

    def test_serial_increments(self, tmp_path):
        r = _make_result(
            np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)),
            u=np.zeros((1, 1)), v=np.zeros((1, 1)),
        )
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_displacement_csv([r] * 3, filename="out.csv")
        lines = _read_lines(path)
        assert lines[9].startswith("1,1,1,")
        assert lines[10].startswith("2,2,2,")
        assert lines[12].startswith("4,4,4,")


class TestSubsetCsvDisplacementEncoding:
    def test_cp932_content_and_crlf_separator(self, tmp_path):
        r = _make_result(
            np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)),
            u=np.zeros((1, 1)), v=np.zeros((1, 1)),
        )
        ex = ResultExporter(str(tmp_path))
        path = ex.to_subset_displacement_csv([r], filename="out.csv")
        raw = path.read_bytes()
        assert b"\r\n" in raw
        assert "変位".encode("cp932") in raw


class TestSubsetCsvDisplacementErrors:
    def test_empty_results_raises(self, tmp_path):
        ex = ResultExporter(str(tmp_path))
        from src.i18n import tr

        with pytest.raises(ValueError) as raised:
            ex.to_subset_displacement_csv([], filename="out.csv")
        assert str(raised.value) == tr(
            "解析結果がありません。解析を完了してから書き出してください。"
        )

    def test_mid_write_failure_preserves_existing_file_and_cleans_temp(
        self, tmp_path, monkeypatch,
    ):
        import src.core.io_handler as io_handler

        target = tmp_path / "out.csv"
        old_bytes = "既存の変位出力".encode("cp932")
        target.write_bytes(old_bytes)
        result = _make_result(
            np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)),
            u=np.zeros((1, 1)), v=np.zeros((1, 1)),
        )
        # Data rows bypass csv.writer; fail while writing the second one
        # (the fourth CSV row after the header and the reference row).
        real_write = io_handler._SubsetCsvRowWriter.write
        row_count = 0

        def _failing_write(self, prefix, values):
            nonlocal row_count
            row_count += 1
            if row_count == 2:
                raise OSError("injected subset displacement write failure")
            return real_write(self, prefix, values)

        monkeypatch.setattr(io_handler._SubsetCsvRowWriter, "write", _failing_write)
        ex = ResultExporter(str(tmp_path))

        with pytest.raises(
            OSError, match="injected subset displacement write failure"
        ):
            ex.to_subset_displacement_csv(
                [result, result], filename=target.name
            )

        assert target.read_bytes() == old_bytes
        assert not list(tmp_path.glob(".shinari-export-*"))
