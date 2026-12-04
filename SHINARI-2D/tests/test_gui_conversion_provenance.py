"""Measured conversion metadata remains attached to the analysis that used it."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from src.gui.imaging_panel import record_input_intensity_conversion


def test_conversion_metadata_is_copied_and_stale_metadata_is_removed():
    metadata = {"range": {"lo": 3.0, "hi": 1200.0}, "range_source": "analysis"}
    preset = {"input_intensity_conversion": {"old": True}}
    loader = SimpleNamespace(high_bit_display_metadata=lambda: metadata)
    record_input_intensity_conversion(preset, loader)
    assert preset["input_intensity_conversion"] == metadata
    metadata["range"]["lo"] = 99
    assert preset["input_intensity_conversion"]["range"]["lo"] == 3
    record_input_intensity_conversion(preset, SimpleNamespace(high_bit_display_metadata=lambda: None))
    assert "input_intensity_conversion" not in preset


def test_project_resave_preserves_saved_conversion_without_current_loader_read(main_window):
    metadata = {"lo": 1.0, "hi": 800.0, "range_source": "first_analysis_frame"}
    main_window._analysis_preset_snapshot = {"input_intensity_conversion": metadata}
    saved = main_window._project_preset_dict()
    assert saved["input_intensity_conversion"] == metadata
    saved["input_intensity_conversion"]["lo"] = 999
    assert main_window._analysis_preset_snapshot["input_intensity_conversion"]["lo"] == 1


def test_single_and_both_batch_save_paths_capture_measured_metadata():
    app_tree = ast.parse(Path("src/gui/app_window.py").read_text(encoding="utf-8"))
    done = next(n for n in ast.walk(app_tree) if isinstance(n, ast.FunctionDef) and n.name == "_on_analysis_done")
    calls = [n for n in ast.walk(done) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "record_input_intensity_conversion"]
    assert len(calls) == 1
    batch_tree = ast.parse(Path("src/gui/batch_panel.py").read_text(encoding="utf-8"))
    captures = [n for n in ast.walk(batch_tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "record_input_intensity_conversion"]
    assert len(captures) == 2
    assert all(ast.unparse(n.args[1]) == "loader" for n in captures)


def test_record_function_with_plan(tmp_path):
    import numpy as np
    from src.core.analysis_input import plan_analysis_input_for_loader
    from src.core.dic_engine import DICParameters
    from src.core.io_handler import ImageLoader
    from tests.native_input_support import write_tiff_folder

    folder = tmp_path / "float32"
    write_tiff_folder(folder, [np.linspace(2.2, 3.4, 256, dtype=np.float32).reshape(16, 16)] * 3)
    loader = ImageLoader.from_folder(str(folder))
    try:
        plan = plan_analysis_input_for_loader(loader, None, DICParameters())
        preset = {}
        record_input_intensity_conversion(preset, loader, plan=plan, engine_offset=2.5, engine_scale=1024.0)
        record = preset["input_intensity_conversion"]
        assert record["engine_intensity_offset"] == 2.5
        assert record["engine_intensity_scale"] == 1024.0
        metadata = {"range": {"lo": 3.0, "hi": 1200.0}, "range_source": "analysis"}
        fake = SimpleNamespace(high_bit_display_metadata=lambda: metadata)
        record_input_intensity_conversion(preset, fake, plan=plan)
        assert preset["input_intensity_conversion"] == metadata
        metadata["range"]["lo"] = 99
        assert preset["input_intensity_conversion"]["range"]["lo"] == 3
    finally:
        loader.close()



def _prepare_reference_save(window, monkeypatch):
    """Keep the real save snapshot path while intercepting background I/O."""
    from src.core.dic_engine import DICResult, STRAIN_MEASURE_ENGINEERING
    from src.gui.widgets import release_project_save_ui_lock

    grid = np.zeros((2, 2), dtype=np.float32)
    window._results = [DICResult(
        displacements=np.zeros((2, 2, 2), dtype=np.float32),
        correlation=np.ones_like(grid), exx=grid.copy(), eyy=grid.copy(),
        exy=grid.copy(), grid_x=grid.copy(), grid_y=grid.copy(),
    )]
    analysis = np.linspace(2.2, 3.4, 16 * 20, dtype=np.float32).reshape(16, 20)
    display = np.arange(16 * 20, dtype=np.uint8).reshape(16, 20)
    window._analysis_reference_frame = analysis
    window._analysis_reference_display_frame = display
    # A later source preview must not replace either analysis-time reference.
    window._reference_frame = np.full((16, 20), 99, dtype=np.uint8)
    window._analysis_preset_snapshot = {
        "input_intensity_conversion": {
            "schema": "shinari/intensity-conversion/2",
            "analysis_input_mode": "native", "source_dtype": "float32",
            "display_range": {"lower_intensity": 2.2, "upper_intensity": 3.4},
        },
    }
    launched = []

    def capture(snapshot, cached):
        launched.append((snapshot, cached))
        release_project_save_ui_lock(window, snapshot)

    monkeypatch.setattr(window, "_launch_project_save", capture)
    monkeypatch.setattr(window, "_strain_measure", lambda: STRAIN_MEASURE_ENGINEERING)
    monkeypatch.setattr(window, "_strain_recompute_required", lambda *args: False)
    return analysis, display, launched


def test_gui_save_selects_both_native_references_without_aliasing(
    main_window, monkeypatch, tmp_path,
):
    analysis, display, launched = _prepare_reference_save(main_window, monkeypatch)
    main_window._save_project_to(str(tmp_path / "native-snapshot.dicproj"))

    assert len(launched) == 1
    snapshot = launched[0][0]
    assert snapshot.reference_frame.dtype == np.uint8
    assert snapshot.analysis_reference_frame.dtype == np.float32
    np.testing.assert_array_equal(snapshot.reference_frame, display)
    np.testing.assert_array_equal(snapshot.analysis_reference_frame, analysis)
    assert not np.shares_memory(snapshot.reference_frame, display)
    assert not np.shares_memory(snapshot.analysis_reference_frame, analysis)
    # Saved copies are also independent when the consumer changes them.
    snapshot.reference_frame[:] = 7
    snapshot.analysis_reference_frame[:] = 8
    assert not np.all(display == 7)
    assert not np.all(analysis == 8)


@pytest.mark.parametrize("condition", [
    "legacy", "missing_record", "uint8_source", "uint8_reference",
    "missing_display", "mismatched_display",
])
def test_gui_save_retains_single_reference_when_native_pair_is_unavailable(
    main_window, monkeypatch, tmp_path, condition,
):
    analysis, _, launched = _prepare_reference_save(main_window, monkeypatch)
    conversion = main_window._analysis_preset_snapshot["input_intensity_conversion"]
    if condition == "legacy":
        conversion["analysis_input_mode"] = "legacy_uint8"
    elif condition == "missing_record":
        main_window._analysis_preset_snapshot = {}
    elif condition == "uint8_source":
        conversion["source_dtype"] = "uint8"
    elif condition == "uint8_reference":
        analysis = np.ones_like(analysis, dtype=np.uint8)
        main_window._analysis_reference_frame = analysis
    elif condition == "missing_display":
        main_window._analysis_reference_display_frame = None
    else:
        main_window._analysis_reference_display_frame = np.zeros((16, 21), dtype=np.uint8)

    main_window._save_project_to(str(tmp_path / "single-snapshot.dicproj"))

    assert len(launched) == 1
    snapshot = launched[0][0]
    assert snapshot.analysis_reference_frame is None
    assert snapshot.reference_frame.dtype == analysis.dtype
    np.testing.assert_array_equal(snapshot.reference_frame, analysis)
    assert not np.shares_memory(snapshot.reference_frame, analysis)


def test_deferred_gui_save_keeps_captured_native_pair_and_metadata(
    main_window, monkeypatch, tmp_path,
):
    from src.gui.widgets import release_project_save_ui_lock

    analysis, display, launched = _prepare_reference_save(main_window, monkeypatch)
    expected_analysis, expected_display = analysis.copy(), display.copy()
    monkeypatch.setattr(main_window, "_strain_recompute_required", lambda *args: True)
    monkeypatch.setattr(main_window, "_cached_finite_strain_results", lambda *args: None)
    requested = []
    monkeypatch.setattr(
        main_window, "_request_raw_finite_strain_cache",
        lambda results, **kwargs: requested.append((results, kwargs)) or False,
    )
    monkeypatch.setattr(main_window, "_begin_io_busy", lambda *args: None)
    snapshot = None
    try:
        main_window._save_project_to(str(tmp_path / "deferred-native.dicproj"))
        snapshot = main_window._pending_project_save_request
        assert snapshot is not None
        assert len(requested) == 1
        assert launched == []
        analysis[:] = -1
        display[:] = 0
        main_window._analysis_reference_frame = np.full_like(analysis, 9)
        main_window._analysis_reference_display_frame = np.full_like(display, 9)
        conversion = main_window._analysis_preset_snapshot["input_intensity_conversion"]
        conversion["display_range"]["lower_intensity"] = -10
        cached = list(main_window._results)
        monkeypatch.setattr(main_window, "_cached_finite_strain_results", lambda *args: cached)

        main_window._resume_pending_project_save_if_ready()

        assert main_window._pending_project_save_request is None
        assert len(launched) == 1
        assert launched[0][0] is snapshot
        assert launched[0][1] is cached
        np.testing.assert_array_equal(snapshot.reference_frame, expected_display)
        np.testing.assert_array_equal(snapshot.analysis_reference_frame, expected_analysis)
        assert snapshot.preset["input_intensity_conversion"]["display_range"]["lower_intensity"] == 2.2
    finally:
        main_window._pending_project_save_request = None
        if snapshot is not None:
            release_project_save_ui_lock(main_window, snapshot)



def test_bright_outlier_provenance_is_deep_copied_and_cleared():
    metadata = {"source_dtype": "float32", "bright_outlier_scan": None}
    loader = SimpleNamespace(analysis_input_metadata=lambda **kwargs: metadata)
    plan = SimpleNamespace(mode="native", reason_codes=())
    scan = {"frames": [{"index": 0, "count": 3, "region_xywh": [0, 0, 128, 96]}],
            "max_count": 3, "max_count_index": 0, "max_count_threshold": 0.5}
    preset = {}
    record_input_intensity_conversion(preset, loader, plan=plan, bright_outlier_scan=scan)
    record = preset["input_intensity_conversion"]
    scan["frames"][0]["count"] = 99
    scan["frames"][0]["region_xywh"][0] = 20
    assert record["bright_outlier_scan"]["frames"][0]["count"] == 3
    assert record["bright_outlier_scan"]["frames"][0]["region_xywh"] == [0, 0, 128, 96]
    assert metadata["bright_outlier_scan"] is None
    record_input_intensity_conversion(preset, loader, plan=plan)
    assert preset["input_intensity_conversion"]["bright_outlier_scan"] is None


def test_record_function_writes_engine_stage(tmp_path):
    from src.core.analysis_input import plan_analysis_input_for_loader
    from src.core.dic_engine import DICParameters
    from src.core.io_handler import ImageLoader
    from tests.native_input_support import write_tiff_folder

    folder = tmp_path / "float32-stage"
    write_tiff_folder(folder, [np.linspace(2.2, 3.4, 256, dtype=np.float32).reshape(16, 16)] * 3)
    loader = ImageLoader.from_folder(str(folder))
    try:
        plan = plan_analysis_input_for_loader(loader, None, DICParameters())
        preset = {}
        record_input_intensity_conversion(
            preset, loader, plan=plan, engine_offset=128.0, engine_scale=4.0,
            engine_stage="after_preprocess",
        )
        assert preset["input_intensity_conversion"]["engine_intensity_stage"] == "after_preprocess"
        record_input_intensity_conversion(preset, loader, plan=plan)
        assert preset["input_intensity_conversion"]["engine_intensity_stage"] == "none"
    finally:
        loader.close()
