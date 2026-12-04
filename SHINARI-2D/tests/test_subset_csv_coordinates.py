"""Readable, zero-based grid coordinates in per-subset CSV headings."""
from __future__ import annotations

import csv

import numpy as np
import pytest

from src.core.io_handler import ResultExporter
from tests.test_subset_csv_export import _make_result


COORDINATES = ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2))
STRAIN_COMPONENTS = (
    "縦ひずみ成分εx", "縦ひずみ成分εy", "せん断ひずみ成分εxy",
    "主ひずみε1", "主ひずみε2", "最大せん断ひずみγ1", "ひずみ方向φ",
)


def _two_by_three_result():
    # Binary fractions give independent, exact eight-decimal expectations.
    exx = np.array([[0.125, 0.25, 0.375], [0.5, 0.625, np.nan]])
    exy = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.nan]])
    return _make_result(
        exx, -exx, exy,
        u=[[10.25, 11.5, 12.75], [13.0, 14.25, np.nan]],
        v=[[20.5, 21.75, 22.0], [23.25, 24.5, np.nan]],
    )


@pytest.mark.parametrize("kind", ("displacement", "strain"))
@pytest.mark.parametrize("first_rel_idx, reference_frame, result_frame", ((1, 2001, 2004), (0, 0, 2001)))
def test_every_component_heading_identifies_its_zero_based_grid_value(
    tmp_path, kind, first_rel_idx, reference_frame, result_frame,
):
    exporter = ResultExporter(str(tmp_path))
    method = getattr(exporter, f"to_subset_{kind}_csv")
    path = method(
        [_two_by_three_result()], filename="grid.csv", movie_base_frame=2001,
        movie_frame_step=3, movie_total_frame=6000, first_rel_idx=first_rel_idx,
    )
    raw = path.read_bytes()
    assert b"\n" not in raw.replace(b"\r\n", b"")
    rows = list(csv.reader(raw.decode("cp932").splitlines()))
    components = ("u(pixel)", "v(pixel)") if kind == "displacement" else STRAIN_COMPONENTS
    expected_headers = [
        f"{component}[行={row};列={col}]"
        for row, col in COORDINATES for component in components
    ]
    assert rows[:8] == [
        ["SHINARI-2D-SUBSET-CSV"], ["Version", "1.3.6.0"],
        ["Type", "変位" if kind == "displacement" else "工学ひずみ"],
        ["Unit", "pixel" if kind == "displacement" else "strain"],
        ["Movie Total Frame", "6000"], ["Movie Base Frame", "2001"],
        ["Subset Count", "6"], [],
    ]
    assert rows[8] == ["Serial No", "Strain Frame", "Movie Frame", *expected_headers]
    assert len(rows) == 11
    assert rows[9] == ["1", "1", str(reference_frame), *(["0.00000000"] * len(expected_headers))]
    assert rows[10][:3] == ["2", "2", str(result_frame)]
    values_by_header = dict(zip(rows[8][3:], rows[10][3:]))
    assert len(values_by_header) == len(expected_headers)
    if kind == "displacement":
        expected_values = (
            (10.25, 20.5), (11.5, 21.75), (12.75, 22.0),
            (13.0, 23.25), (14.25, 24.5), (np.nan, np.nan),
        )
    else:
        # exy=0 and exx>eyy: e1=exx, e2=eyy, gamma1=exx-eyy, phi=0 rad.
        expected_values = (
            (0.125, -0.125, 0.0, 0.125, -0.125, 0.25, 0.0),
            (0.25, -0.25, 0.0, 0.25, -0.25, 0.5, 0.0),
            (0.375, -0.375, 0.0, 0.375, -0.375, 0.75, 0.0),
            (0.5, -0.5, 0.0, 0.5, -0.5, 1.0, 0.0),
            (0.625, -0.625, 0.0, 0.625, -0.625, 1.25, 0.0),
            (np.nan,) * 7,
        )
    for (row, col), values in zip(COORDINATES, expected_values):
        for component, value in zip(components, values):
            header = f"{component}[行={row};列={col}]"
            assert values_by_header[header] == ("nan" if np.isnan(value) else f"{value:.8f}")
    width = len(components)
    assert expected_headers[2 * width].endswith("[行=0;列=2]")
    assert expected_headers[3 * width].endswith("[行=1;列=0]")


def test_summary_csv_keeps_statistics_headings_without_subset_coordinates(tmp_path):
    path = ResultExporter(str(tmp_path)).to_csv([_two_by_three_result()])
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    assert rows[0] == [
        "frame", "mean_exx", "std_exx", "mean_eyy", "std_eyy", "mean_exy", "std_exy",
        "mean_u_px", "std_u_px", "mean_v_px", "std_v_px", "mean_corr",
    ]
    assert len(rows) == 2
    assert rows[1][0] == "0"


def test_both_manuals_explain_the_same_zero_based_grid_order():
    from src.gui.help_text import get_help

    ja = get_help("detailed", "ja")
    en = get_help("detailed", "en")
    for text in (ja, en):
        assert "<code>Version,1.4.0.0</code>" in text
        assert "(0,0) → (0,1) → (0,2) → (1,0) → (1,1) → (1,2)" in text
    assert "<code>u(pixel)[行=0;列=0]</code>" in ja
    assert "<code>縦ひずみ成分εx[行=0;列=0]</code>" in ja
    assert "0始まり" in ja
    assert "zero-based" in en and "grid row and column" in en
    assert "labeled in Japanese" in en and "<code>u(pixel)</code>" in en



def test_both_manuals_distinguish_grid_indices_from_image_coordinates():
    from src.gui.help_text import get_help
    ja, en = get_help("detailed", "ja"), get_help("detailed", "en")
    assert "画像の画素座標ではありません" in ja
    assert "not image-pixel coordinates" in en
