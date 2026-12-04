"""Test progressive-subset provenance persistence, hover text, and static-layer diagnostics."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest

from src.core.dic_engine import DICResult, recompute_result_strain_measure
from src.core.io_handler import ProjectFile
from src.core.static_layer import (
    GHOST_CELL_REPAIR_DIAGNOSTICS_KEY,
    STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY,
)


def _rewrite_archive(path, replacements) -> None:
    with zipfile.ZipFile(path, "r") as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    entries.update(replacements)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in entries.items():
            archive.writestr(name, payload)


def _result(subset_map=None) -> DICResult:
    rows = cols = 3
    grid_x, grid_y = np.meshgrid(
        np.arange(cols, dtype=np.float32) * 6.0 + 20.0,
        np.arange(rows, dtype=np.float32) * 6.0 + 30.0,
    )
    u = np.full((rows, cols), 0.25, dtype=np.float32)
    v = np.full((rows, cols), -0.5, dtype=np.float32)
    zero = np.zeros((rows, cols), dtype=np.float32)
    return DICResult(
        displacements=np.stack([u, v], axis=-1),
        correlation=np.full((rows, cols), 0.98, dtype=np.float32),
        exx=zero.copy(),
        eyy=zero.copy(),
        exy=zero.copy(),
        grid_x=grid_x,
        grid_y=grid_y,
        backend="OpenCV/TplMatch+ProgressiveSubset",
        progressive_subset_size=subset_map,
    )


def test_project_roundtrip_preserves_progressive_subset_size(tmp_path) -> None:
    first_map = np.array(
        [[33, 29, 25], [21, 17, 15], [15, 15, 0]], dtype=np.uint32
    )
    second_map = np.array(
        [[15, 17, 21], [25, 29, 33], [0, 15, 17]], dtype=np.uint32
    )
    results = [_result(first_map), _result(second_map)]
    path = ProjectFile.save(
        str(tmp_path / "progressive.dicproj"),
        preset={"method": "TplMatch", "subset_size": 15},
        results=results,
    )

    with zipfile.ZipFile(path) as archive:
        with np.load(io.BytesIO(archive.read(ProjectFile.RESULTS_NAME))) as data:
            stored = np.asarray(data["progressive_subset_size"])
    assert stored.shape == (2, 3, 3)
    assert stored.dtype == np.uint32
    np.testing.assert_array_equal(stored[0], first_map)
    np.testing.assert_array_equal(stored[1], second_map)

    restored = ProjectFile.load(str(path)).results
    np.testing.assert_array_equal(restored[0].progressive_subset_size, first_map)
    np.testing.assert_array_equal(restored[1].progressive_subset_size, second_map)


def test_version_1_7_project_without_subset_provenance_loads(tmp_path) -> None:
    path = ProjectFile.save(
        str(tmp_path / "ordinary.dicproj"),
        preset={"method": "TplMatch", "subset_size": 15},
        results=[_result()],
    )

    with zipfile.ZipFile(path) as archive:
        with np.load(io.BytesIO(archive.read(ProjectFile.RESULTS_NAME))) as data:
            assert "progressive_subset_size" not in data.files
        metadata = json.loads(
            archive.read(ProjectFile.PROJECT_NAME).decode("utf-8")
        )
    metadata["version"] = "1.7"
    _rewrite_archive(
        path,
        {
            ProjectFile.PROJECT_NAME: json.dumps(
                metadata, ensure_ascii=False
            ).encode("utf-8")
        },
    )
    restored = ProjectFile.load(str(path)).results[0]
    assert restored.progressive_subset_size is None


def test_mixed_subset_provenance_is_rejected_without_overwriting(tmp_path) -> None:
    path = ProjectFile.save(
        str(tmp_path / "existing.dicproj"),
        preset={"marker": "existing"},
        results=[_result()],
    )
    before = path.read_bytes()
    subset_map = np.full((3, 3), 17, dtype=np.uint32)

    with pytest.raises(ValueError, match="every result frame"):
        ProjectFile.save(
            str(path),
            preset={"marker": "replacement"},
            results=[_result(subset_map), _result()],
        )
    assert path.read_bytes() == before


@pytest.mark.parametrize("invalid_kind", ["shape", "float", "range"])
def test_invalid_saved_subset_provenance_is_discarded_preserving_displacements(
    tmp_path, invalid_kind
) -> None:
    subset_map = np.full((3, 3), 17, dtype=np.uint32)
    original = _result(subset_map)
    path = ProjectFile.save(
        str(tmp_path / f"invalid-{invalid_kind}.dicproj"),
        preset={"method": "TplMatch", "subset_size": 15},
        results=[original],
    )
    with zipfile.ZipFile(path, "r") as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    with np.load(io.BytesIO(entries[ProjectFile.RESULTS_NAME])) as data:
        payload = {name: np.asarray(data[name]) for name in data.files}
    if invalid_kind == "shape":
        invalid = np.ones((1, 2, 2), dtype=np.uint32)
    elif invalid_kind == "float":
        invalid = np.ones((1, 3, 3), dtype=np.float32)
    else:
        invalid = np.full((1, 3, 3), 2**32, dtype=np.uint64)
    payload["progressive_subset_size"] = invalid
    result_buffer = io.BytesIO()
    np.savez_compressed(result_buffer, **payload)
    _rewrite_archive(
        path, {ProjectFile.RESULTS_NAME: result_buffer.getvalue()}
    )

    restored = ProjectFile.load(str(path)).results[0]
    assert restored.progressive_subset_size is None
    np.testing.assert_array_equal(restored.u, original.u)
    np.testing.assert_array_equal(restored.v, original.v)


def test_strain_recomputation_keeps_subset_provenance() -> None:
    subset_map = np.full((3, 3), 17, dtype=np.uint32)
    result = _result(subset_map)
    converted = recompute_result_strain_measure(
        result, "green_lagrange", step=6.0
    )
    assert converted.progressive_subset_size is subset_map


def test_hover_appends_used_progressive_subset_size(main_window) -> None:
    subset_map = np.full((3, 3), 17, dtype=np.uint32)
    result = _result(subset_map)
    main_window._current_result = result
    main_window._results = [result]

    main_window._show_hover_values(1, 1)
    message = main_window.statusBar().currentMessage()
    assert (
        "採用サブセット=17×17px" in message
        or "used subset=17x17px" in message
    )


@pytest.mark.parametrize("scenario,width1,width2", [
    ("ordinary", "33", "33"),
    ("mudic", None, None),
    ("progressive", "17-33", "25"),
    ("legacy_progressive", None, None),
    ("unrecorded", None, None),
])
def test_colorbar_and_saved_png_use_the_displayed_frames_record(
    main_window, monkeypatch, tmp_path, scenario, width1, width2,
):
    import cv2
    from src.gui.batch_panel import dic_parameters_from_preset
    from src.gui.plot_export import save_snapshot_dir
    from src.i18n import tr

    preset = {"method": "muDIC" if scenario == "mudic" else "TplMatch",
              "subset_size": 33, "mudic_seed": 9}
    if scenario in ("progressive", "legacy_progressive"):
        preset["subset_size"] = 17
        preset["progressive_subset"] = {"enabled": True, "start_subset_size": 33,
                                        "subset_step": 4, "refine_search_radii": [2]}
    if scenario == "unrecorded":
        preset = {}
    if scenario == "progressive":
        first = np.array([[17, 33, 0], [0, 17, 0], [0, 0, 0]], dtype=np.uint32)
        second = np.full((3, 3), 25, dtype=np.uint32)
    else:
        first = second = None
    path = ProjectFile.save(str(tmp_path / "record.dicproj"), preset=preset,
                            results=[_result(first), _result(second)])
    project = ProjectFile.load(str(path))
    w = main_window
    w._analysis_params = dic_parameters_from_preset(project.preset)
    w._analysis_preset_snapshot = project.preset
    w._spin_subset.setValue(21)
    w._results = project.results
    background = np.zeros((180, 200, 3), dtype=np.uint8)
    monkeypatch.setattr(w, "_compose_display_image", lambda **kw: background)
    monkeypatch.setattr(w, "_selected_display_mode", lambda: "heatmap_raw")
    monkeypatch.setattr(w, "_selected_overlay_key", lambda: "u")
    out = tmp_path / "png"
    save_snapshot_dir(out)

    for index, width in enumerate((width1, width2)):
        result = project.results[index]
        w._current_result = result
        w._update_colorbar(result.u, "u", result)
        extra = [] if width is None else [tr("サブセット={size}px").format(size=width)]
        assert w._colorbar._title.splitlines() == [w._overlay_short_label("u"), *extra]
        assert w._colorbar.toolTip() == w._colorbar._title.replace("\n", " · ")

        existing = set(out.glob("*.png"))
        w._export_view_png()
        (written,) = set(out.glob("*.png")) - existing
        png = cv2.imdecode(np.fromfile(written, np.uint8), cv2.IMREAD_COLOR)
        low, high = w._resolve_overlay_range(result.u, "u")
        label = "U" if width is None else f"U\nsubset={width}px"
        expected = w._render_colorbar_strip(background.shape[0], low, high, label)
        np.testing.assert_array_equal(png[:, background.shape[1]:], expected)


def test_filtered_frame_without_provenance_has_no_inferred_subset(main_window):
    from types import SimpleNamespace

    w = main_window
    w._analysis_params = SimpleNamespace(method="TplMatch", subset_size=33)
    w._current_result = _result(np.full((3, 3), 17, dtype=np.uint32))
    filtered = _result()
    filtered.backend = "TplMatch+tfilter"
    assert w._colorbar_subset_width(filtered) is None
    filtered.progressive_subset_size = np.zeros((3, 3), dtype=np.uint32)
    assert w._colorbar_subset_width(filtered) is None
    filtered.backend = ""
    w._analysis_preset_snapshot = {}
    filtered.progressive_subset_size[0, 0] = 25
    # A point's recorded measurement is usable even if the solver name is absent.
    assert w._colorbar_subset_width(filtered) == "25"


def test_hover_uses_provenance_from_selected_display_result(
    main_window, monkeypatch
) -> None:
    raw = _result(np.full((3, 3), 17, dtype=np.uint32))
    derived = _result(np.zeros((3, 3), dtype=np.uint32))
    main_window._current_result = raw
    main_window._results = [raw]
    monkeypatch.setattr(
        main_window, "_select_result_for_mode", lambda result, mode: derived
    )

    main_window._show_hover_values(1, 1)
    message = main_window.statusBar().currentMessage()
    assert "U=" in message or "相関" in message
    assert "採用サブセット=" not in message
    assert "used subset=" not in message


@pytest.mark.parametrize("map_kind", ["none", "zero"])
def test_hover_omits_unknown_subset_size(main_window, map_kind) -> None:
    subset_map = (
        None
        if map_kind == "none"
        else np.zeros((3, 3), dtype=np.uint32)
    )
    result = _result(subset_map)
    main_window._current_result = result
    main_window._results = [result]

    main_window._show_hover_values(1, 1)
    message = main_window.statusBar().currentMessage()
    assert "U=" in message or "相関" in message
    assert "採用サブセット=" not in message
    assert "used subset=" not in message


def test_empty_current_diagnostics_preserve_loaded_summary(main_window) -> None:
    saved = {
        "schema_version": 1,
        "point_count": 9,
        "progressive_success_count": 8,
        "single_pass_fallback_count": 1,
    }
    main_window._analysis_preset_snapshot = {
        "progressive_subset_diagnostics": saved
    }
    main_window._results = [_result()]

    preset = main_window._project_preset_dict()
    assert preset["progressive_subset_diagnostics"] == saved


def test_main_window_aggregates_progressive_icgn_diagnostics(
    main_window,
) -> None:
    results = [_result(), _result()]
    results[0].progressive_diagnostics = {
        "point_count": 9,
        "icgn_refinement_attempt_count": 8,
        "icgn_refinement_success_count": 7,
        "icgn_refinement_retained_count": 1,
        "fallback_reasons": {},
    }
    results[1].progressive_diagnostics = {
        "point_count": 9,
        "icgn_refinement_attempt_count": 6,
        "icgn_refinement_success_count": 5,
        "icgn_refinement_retained_count": 1,
        "fallback_reasons": {},
    }

    summary = main_window._aggregate_progressive_diagnostics(results)

    assert summary["icgn_refinement_attempt_count"] == 14
    assert summary["icgn_refinement_success_count"] == 12
    assert summary["icgn_refinement_retained_count"] == 2


def test_resave_preserves_loaded_static_layer_execution_diagnostics(
    main_window,
) -> None:
    repair = {
        "version": 2,
        "status": "repaired",
        "actually_changed_frame_cells": 7,
    }
    product = {
        "policy_id": "validated-product-policy",
        "whole_stack_background_support": True,
    }
    main_window._analysis_preset_snapshot = {
        GHOST_CELL_REPAIR_DIAGNOSTICS_KEY: repair,
        STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY: product,
    }
    main_window._results = [_result()]

    preset = main_window._project_preset_dict()

    assert preset[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY] == repair
    assert preset[STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY] == product
    assert preset[GHOST_CELL_REPAIR_DIAGNOSTICS_KEY] is not repair
    assert preset[STATIC_LAYER_PRODUCT_DIAGNOSTICS_KEY] is not product


def _combined_results():
    """Two images analysed with progressive reduction and the incremental initial guess."""
    from src.core.dic_engine import DICEngine, DICParameters
    from tests.carryover_progressive_support import (
        analytic_image, analytic_texture, motion,
    )

    texture = analytic_texture(202611071)
    params = DICParameters(
        subset_size=21, step_size=14, search_range=6, fixed_reference_carryover=True,
        subpixel_method="icgn", n_workers=1,
        extra={"intensity_mode": "native", "progressive_subset": {
            "enabled": True, "start_subset_size": 33, "subset_step": 4,
            "refine_search_radii": [2, 4, 6]}})
    engine = DICEngine(params)
    try:
        engine.set_reference_image(analytic_image(texture, motion()), (55, 55, 91, 91))
        return [engine.process_frame(analytic_image(texture, motion(rotation_deg=1.5 * k)))
                for k in (1, 2)]
    finally:
        engine.close()


def test_combined_carryover_analysis_round_trips_subset_sizes(tmp_path) -> None:
    results = _combined_results()
    # With IC-GN every image runs the chain for every point (1.23.0).
    for result in results:
        assert result.progressive_diagnostics["progressive_attempt_count"] == 36
        assert result.progressive_diagnostics["carryover_start_count"] == 0
    path = ProjectFile.save(
        str(tmp_path / "combined.dicproj"),
        preset={"method": "TplMatch", "subset_size": 21,
                "fixed_reference_carryover": True,
                "progressive_subset": {"enabled": True}},
        results=results,
    )
    restored = ProjectFile.load(str(path)).results
    for original, loaded in zip(results, restored):
        assert loaded.progressive_subset_size.dtype == np.uint32
        np.testing.assert_array_equal(loaded.progressive_subset_size,
                                      original.progressive_subset_size)
        np.testing.assert_array_equal(loaded.displacements, original.displacements)
    np.testing.assert_array_equal(restored[1].progressive_subset_size, 21)


@pytest.mark.parametrize("owner", ["window", "batch"])
def test_aggregates_add_the_combined_counts_only_when_present(main_window, owner) -> None:
    from src.gui.batch_panel import _aggregate_progressive_diagnostics

    aggregate = (main_window._aggregate_progressive_diagnostics if owner == "window"
                 else _aggregate_progressive_diagnostics)
    alone = [_result(), _result()]
    for result in alone:
        result.progressive_diagnostics = {
            "point_count": 9, "progressive_success_count": 9,
            "target_subset_success_count": 9, "fallback_reasons": {}}
    summary = aggregate(alone)
    assert "carryover_start_count" not in summary
    assert "progressive_attempt_count" not in summary
    assert summary["point_count"] == 18

    combined = _combined_results()
    summary = aggregate(combined)
    assert summary["frames_with_diagnostics"] == 2
    assert summary["point_count"] == 72
    assert summary["progressive_attempt_count"] == sum(
        r.progressive_diagnostics["progressive_attempt_count"] for r in combined)
    assert summary["carryover_start_count"] == sum(
        r.progressive_diagnostics["carryover_start_count"] for r in combined)
    assert summary["carryover_start_count"] + summary["progressive_attempt_count"] == 72
    assert summary["schema_version"] == 1
