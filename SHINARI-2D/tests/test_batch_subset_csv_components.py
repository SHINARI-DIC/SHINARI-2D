"""The batch analysis chooses its per-subset CSV values as the single analysis does."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog


ORDER_STRAIN = ("exx", "eyy", "exy", "e1", "e2", "gamma_max", "theta_p")


def test_switching_the_csv_on_asks_for_values_and_cancel_turns_it_off(main_window, monkeypatch):
    panel = main_window._batch_panel
    asked = []
    answers = [("u", "v", "correlation"), None]
    monkeypatch.setattr(panel, "_csv_options_provider",
                        lambda **kw: (asked.append(kw), answers.pop(0))[1])
    assert panel._chk_csv.isChecked() and panel._csv_components == ORDER_STRAIN
    panel._chk_csv.click()          # off: nothing to choose
    assert not panel._chk_csv.isChecked() and asked == []
    assert panel._lbl_csv_components.isHidden()
    panel._chk_csv.click()          # on: the values are chosen
    assert panel._chk_csv.isChecked()
    assert asked[0]["default_components"] == ORDER_STRAIN
    assert asked[0]["correlation_available"] is True
    assert asked[0]["incompressibility_mode"] is None
    assert panel._csv_components == ("u", "v", "correlation")
    assert panel._lbl_csv_components.text() == "U, V, 相関係数"
    assert not panel._lbl_csv_components.isHidden()
    panel._chk_csv.click()
    panel._chk_csv.click()          # cancelled: off, the earlier values kept
    assert not panel._chk_csv.isChecked()
    assert panel._csv_components == ("u", "v", "correlation")


def test_csv_check_box_settles_at_every_width(main_window, app):
    # The sidebar rewraps a check box to its width. A wrapping label on the
    # same row made both rewrap each other hundreds of times a second.
    import time

    scroll = main_window._batch_scroll
    original_parent = scroll.parentWidget()
    check = main_window._batch_panel._chk_csv
    scroll.setParent(None)
    try:
        scroll.show()
        for width in range(260, 700, 40):
            scroll.resize(width, 700)
            end = time.perf_counter() + 0.2
            while time.perf_counter() < end:
                app.processEvents()
            last, changes = check.text(), 0
            end = time.perf_counter() + 0.3
            while time.perf_counter() < end:
                app.processEvents()
                if check.text() != last:
                    last, changes = check.text(), changes + 1
            assert changes == 0, f"rewrapping at {width} px"
    finally:
        scroll.hide()
        scroll.setParent(original_parent)


@pytest.mark.parametrize("measure,mode", [("engineering", "finite"), ("green_lagrange", None)])
def test_the_batch_choice_offers_the_settings_in_use(main_window, monkeypatch, measure, mode):
    # As in the single analysis, the incompressibility values need engineering strain.
    panel = main_window._batch_panel
    asked = []
    monkeypatch.setattr(panel, "_csv_options_provider", lambda **kw: asked.append(kw) or ("u",))
    monkeypatch.setattr(panel, "_resolve_extra_preset", lambda: {
        "incompressibility_enabled": True, "incompressibility_formula": "finite",
        "strain_measure": measure})
    panel._chk_csv.click()
    panel._chk_csv.click()
    assert asked[0]["incompressibility_mode"] == mode
    assert asked[0]["strain_measure"] == measure


def test_starting_drops_values_the_settings_no_longer_offer(main_window, monkeypatch):
    from dataclasses import replace
    from src.gui import batch_panel as bp

    panel = main_window._batch_panel
    panel._csv_components = ("u", "ezz", "correlation")
    params = replace(main_window._build_current_params(), method="muDIC")
    monkeypatch.setattr(panel, "_resolve_params", lambda: params)
    monkeypatch.setattr(panel, "_resolve_extra_preset", lambda: {})
    offered, options = panel._csv_offer()
    assert "correlation" not in offered and "ezz" not in offered
    assert options["correlation_available"] is False
    # Nothing left to write: the start stops with a message instead of an empty CSV.
    panel._csv_components = ("correlation",)
    warnings = []
    monkeypatch.setattr(bp.QMessageBox, "warning", lambda *a, **_k: warnings.append(a[2]))
    monkeypatch.setattr(bp, "BatchAnalysisThread",
                        lambda *a, **k: pytest.fail("batch started without CSV values"))
    jobs = [bp.BatchJob(path=Path("clip.avi"), fps=30.0, start_frame=0, end_frame=2,
                        step=1, n_source_frames=2)]
    monkeypatch.setattr(panel, "_row_to_job", lambda row: jobs[0])
    monkeypatch.setattr(panel._table, "rowCount", lambda: 1)
    panel._toggle_batch()
    assert warnings and "書き出せる値がありません" in warnings[0]


def test_single_analysis_dialog_chooses_batch_values_without_a_state(main_window, monkeypatch):
    from src.gui import app_window as aw

    seen = {}

    def accept(dialog):
        seen.update(state=dialog._state_combo.isHidden(), estimate=dialog._estimate.isHidden(),
                    keys=set(dialog._checks))
        dialog._checks["correlation"].setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(aw._SubsetCsvOptionsDialog, "exec", accept)
    chosen = main_window._ask_batch_subset_csv_components(
        default_components=("u", "v"), correlation_available=True,
        incompressibility_mode="linear", strain_measure="engineering")
    assert chosen == ("u", "v", "correlation")
    assert seen["state"] and seen["estimate"]
    assert {"ezz", "gamma_eq"} <= seen["keys"] and "ezz_finite" not in seen["keys"]
    monkeypatch.setattr(aw._SubsetCsvOptionsDialog, "exec", lambda _dialog: QDialog.Rejected)
    assert main_window._ask_batch_subset_csv_components(
        default_components=("u",), correlation_available=False,
        incompressibility_mode=None, strain_measure="engineering") is None


@pytest.mark.parametrize("components,suffix", [
    (("v", "u"), "_displacement.csv"),
    (ORDER_STRAIN, "_strain.csv"),
    (("exx",), "_components.csv"),
    (("u", "v", "correlation"), "_components.csv"),
])
def test_file_names_follow_the_single_analysis_defaults(tmp_path, components, suffix):
    from src.gui import batch_panel

    assert batch_panel._subset_csv_suffix(components) == suffix
    csv_root = tmp_path / "csv"
    csv_root.mkdir()
    (csv_root / f"clip{suffix}").write_text("old", encoding="utf-8")
    job = batch_panel.BatchJob(path=tmp_path / "clip.avi", fps=30.0, start_frame=0,
                               end_frame=2, step=1, n_source_frames=2)
    names = batch_panel._allocate_output_basenames(
        [job], tmp_path / "projects", csv_root, export_strain=False,
        export_displacement=False, csv_components=components)
    assert names == ["clip_2"]


@pytest.mark.parametrize("preset,state", [
    (None, "raw"),
    ({"correction_enabled": True}, "corrected"),
    ({"tf_apply_on_output": True, "tf_ma_on": True}, "filtered"),
])
def test_the_header_names_the_processing_of_the_batch(preset, state):
    from src.gui import batch_panel

    assert batch_panel._batch_csv_export_state(preset) == state


def test_a_job_writes_one_csv_with_the_chosen_values(tmp_path):
    from src.core.dic_engine import DICParameters, DICResult
    from src.core.io_handler import ResultExporter
    from src.gui import batch_panel

    data = np.arange(6, dtype=np.float32).reshape(2, 3) / 100
    results = [DICResult(displacements=np.stack([data, -data], axis=-1),
                         correlation=np.full_like(data, 0.9), exx=data, eyy=-data,
                         exy=data / 2, grid_x=data, grid_y=data)]
    exporter = ResultExporter(str(tmp_path))
    components = ("u", "v", "exx", "correlation")
    path = exporter.to_subset_components_csv(
        results, components, filename="clip" + batch_panel._subset_csv_suffix(components),
        type_label=batch_panel._components_csv_type_label(
            components, DICParameters(), "engineering"),
        export_state=batch_panel._batch_csv_export_state({"correction_enabled": True}),
        strain_measure="engineering")
    head = Path(path).read_text(encoding="cp932").splitlines()[:9]
    assert Path(path).name == "clip_components.csv"
    assert "Type,工学ひずみ" in head
    assert "Components,u;v;exx;correlation" in head
    assert "Export State,corrected" in head
    assert batch_panel._components_csv_type_label(("u", "v"), DICParameters(), "engineering") == "変位"
    assert batch_panel._components_csv_type_label(("correlation",), DICParameters(), "engineering") == "相関係数"


@pytest.mark.parametrize("apply_to_output", [False, True])
def test_batch_csv_filter_choice_changes_csv_values_but_keeps_raw_project(tmp_path, apply_to_output):
    """Follow the same job export as the batch panel and read both delivered files."""
    import csv
    import cv2
    from src.core.io_handler import ProjectFile
    from src.gui.batch_panel import _run_one_job_in_subprocess

    folder = tmp_path / "speckle"
    folder.mkdir()
    ref = np.random.default_rng(47).integers(0, 256, (80, 80), dtype=np.uint8)
    # Frame five (one-based CSV numbering) moves right by three pixels for one frame.
    for frame in range(9):
        image = np.roll(ref, 3, axis=1) if frame == 4 else ref
        assert cv2.imwrite(str(folder / f"{frame:02d}.tif"), image)
    outcome = _run_one_job_in_subprocess(
        {"path": str(folder), "n_source_frames": 9, "start_frame": 0,
         "end_frame": 9, "step": 1, "fps": 30.0},
        {"method": "TplMatch", "subset_size": 15, "step_size": 10,
         "search_range": 8, "fixed_reference_carryover": True},
        str(tmp_path / "projects"), str(tmp_path / "csv"), False, False, None, 1,
        extra_preset={"tf_apply_on_output": apply_to_output, "tf_median_on": True,
                      "tf_median_window": 3}, csv_components=("u",),
    )
    assert outcome["status"] == "ok", outcome
    raw_u = ProjectFile.load(outcome["project_dir"]).results[3].u
    assert np.nanmedian(raw_u) == pytest.approx(3, abs=0.05)
    path, = (tmp_path / "csv").glob("*.csv")
    with path.open(encoding="cp932", newline="") as stream:
        rows = list(csv.reader(stream))
    assert ["Export State", "filtered" if apply_to_output else "raw"] in rows
    header_index = next(i for i, row in enumerate(rows) if row[:1] == ["Serial No"])
    row, = (r for r in rows[header_index + 1:] if r[2] == "5")
    assert np.nanmedian(np.array(row[3:], dtype=float)) == pytest.approx(
        0 if apply_to_output else 3, abs=0.05)
