import os
from pathlib import Path

from src.core.path_safety import (
    first_path_conflict,
    path_identity,
    paths_overlap,
    same_path,
)


def test_path_identity_normalizes_relative_components_and_case(tmp_path: Path):
    target = tmp_path / "Data" / "movie.avi"
    alternate = tmp_path / "Data" / ".." / "Data" / "movie.avi"
    assert same_path(target, alternate)
    if os.name == "nt":
        upper = str(target).upper()
        lower = str(target).lower()
        # These path comparisons ignore letter case on Windows.
        assert path_identity(upper) == path_identity(lower)
        assert same_path(upper, lower)


def test_paths_overlap_detects_equal_and_nested_paths_but_not_siblings(
    tmp_path: Path,
):
    source = tmp_path / "input"
    assert paths_overlap(source, source)
    assert paths_overlap(source, source / "frames" / "Img000001.tif")
    assert not paths_overlap(source / "a.tif", source / "b.tif")


def test_first_path_conflict_checks_outputs_against_inputs_and_each_other(
    tmp_path: Path,
):
    source = tmp_path / "input"
    output = source / "processed"
    assert first_path_conflict([output], [source]) == (
        output.resolve(),
        source.resolve(),
    )

    duplicate = tmp_path / "result.csv"
    assert first_path_conflict([duplicate, duplicate], []) == (
        duplicate.resolve(),
        duplicate.resolve(),
    )
    assert first_path_conflict(
        [tmp_path / "a.csv", tmp_path / "b.csv"], [source]
    ) is None
