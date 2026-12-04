"""Tests for preprocessing CLI arguments, validation, progress, and cancellation.

Serial and parallel TIFF outputs are compared as decoded arrays for
two synthetic image series.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest


def test_pool_worker_finishes_after_first_interrupt_and_honors_second():
    import signal
    from concurrent.futures import ProcessPoolExecutor
    from src.preprocess.batch import _initialize_batch_worker

    with ProcessPoolExecutor(max_workers=1, initializer=_initialize_batch_worker) as executor:
        executor.submit(signal.raise_signal, signal.SIGINT).result(timeout=30)
        with pytest.raises(KeyboardInterrupt):
            executor.submit(signal.raise_signal, signal.SIGINT).result(timeout=30)

@pytest.fixture(autouse=True)
def _fixed_help_columns(monkeypatch):
    monkeypatch.setenv("COLUMNS", "120")
import tifffile

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# The command is implemented in scripts/preprocess_batch.py.
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

import preprocess_batch as batch_cli  # noqa: E402


# ============================================================
# Argument parser / worker resolution
# ============================================================



@pytest.fixture(autouse=True)
def _restore_process_runtime_settings():
    """Restore settings changed by worker helpers and CLI signal registration."""
    import cv2
    import os
    import signal
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    threads = cv2.getNumThreads()
    interrupt_handler = signal.getsignal(signal.SIGINT)
    try:
        yield
    finally:
        cv2.setNumThreads(threads)
        signal.signal(signal.SIGINT, interrupt_handler)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

def test_parser_describes_generic_inputs_and_explicit_video_playback_rate() -> None:
    help_text = batch_cli.build_parser().format_help()
    assert help_text.startswith("usage: preprocess_batch")
    assert "--three-level-root" in help_text
    assert "--inputs" in help_text
    normalized = " ".join(help_text.split())
    assert "Review AVI playback rate" in normalized
    assert "required for AVI output" in normalized
    assert "capture rate is not inferred" in normalized
    assert (
        "The AVI needs --fps and an enabled Display range step "
        "(brightness/contrast range measurement) in the pipeline; "
        "otherwise add --no-avi."
    ) in normalized
    doc = batch_cli.__doc__ or ""
    # The example uses the setup-created Python environment and identifies
    # the application subfolder that contains the script as its working directory.
    assert (
        '& "$env:LOCALAPPDATA\\SHINARI-2D\\venv\\Scripts\\python.exe" '
        ".\\scripts\\preprocess_batch.py --preset"
    ) in doc
    normalized_doc = " ".join(doc.split())
    assert "open the SHINARI-2D subfolder" in normalized_doc
    assert "Start_Preprocess.bat" in normalized_doc
    assert "python scripts/preprocess_batch.py" not in doc
    assert "enabled Display range step" in normalized_doc


def test_three_level_options_use_generic_folder_names() -> None:
    parser = batch_cli.build_parser()
    args = parser.parse_args([
        "--preset", "x.json", "--three-level-root", "images",
        "--group", "set_A", "--filter", "series_",
    ])
    assert args.input_root == Path("images")
    assert args.group == ["set_A"]
    assert args.filter == "series_"
    assert args.fps is None
    help_text = parser.format_help()
    assert "--angle" not in help_text
    assert "--input-root" not in help_text
    assert "old name" not in help_text

def test_parser_accepts_max_workers() -> None:
    args = batch_cli.build_parser().parse_args(
        ["--preset", "x.json", "--inputs", "a", "--output-dir", "o",
         "--max-workers", "4"]
    )
    assert args.max_workers == "4"


def test_parser_jobs_alias() -> None:
    args = batch_cli.build_parser().parse_args(
        ["--preset", "x.json", "--inputs", "a", "--output-dir", "o", "--jobs", "3"]
    )
    assert args.max_workers == "3"


def test_resolve_max_workers_default_is_serial() -> None:
    assert batch_cli._resolve_max_workers(None, n_tasks=5) == 1
    assert batch_cli._resolve_max_workers("", n_tasks=5) == 1
    assert batch_cli._resolve_max_workers("1", n_tasks=5) == 1


def test_resolve_max_workers_explicit_int() -> None:
    assert batch_cli._resolve_max_workers("4", n_tasks=10) == 4


def test_resolve_max_workers_auto() -> None:
    n = batch_cli._resolve_max_workers("auto", n_tasks=10)
    assert n >= 1  # Detected worker count depends on the current machine.


def test_resolve_max_workers_invalid_falls_back_to_serial() -> None:
    assert batch_cli._resolve_max_workers("garbage", n_tasks=10) == 1


# ============================================================
# Synthetic inputs and AVI argument validation
# ============================================================

def _make_layout_and_preset(tmp: Path) -> Path:
    bg = tmp / "flat_field.tif"
    tifffile.imwrite(str(bg), np.full((6, 6), 2.0, dtype=np.float32))
    rng = np.random.default_rng(0)
    for series_name in ("series_a", "series_b"):
        seq = tmp / "set_A" / series_name / "tif"
        seq.mkdir(parents=True)
        for i in range(3):
            tifffile.imwrite(
                str(seq / f"Img{i:06d}.tif"),
                rng.uniform(1.0, 8.0, size=(6, 6)).astype(np.float32),
            )
    preset = tmp / "preset.json"
    preset.write_text(
        json.dumps({
            "schema_version": "1.0",
            "steps": [
                {"name": "i0_correction", "enabled": True,
                 "params": {"bg_path": str(bg).replace("\\", "/")}},
                {"name": "outlier_removal", "enabled": True,
                 "params": {"radius": 1, "threshold": 1.0, "which": "Bright"}},
            ],
        }, indent=2),
        encoding="utf-8",
    )
    return preset


def test_avi_requires_an_explicit_playback_rate(tmp_path: Path, caplog) -> None:
    preset = _make_layout_and_preset(tmp_path)
    common = [
        "--preset", str(preset), "--three-level-root", str(tmp_path),
        "--group", "set_A",
    ]
    assert batch_cli.main(common) == 2
    assert "requires --fps" in caplog.text
    assert not list(tmp_path.rglob("*.avi"))
    data = json.loads(preset.read_text(encoding="utf-8"))
    data["steps"].append({"name": "bc_adjust", "enabled": True, "params": {}})
    preset.write_text(json.dumps(data), encoding="utf-8")
    for invalid_rate in ("0", "nan"):
        caplog.clear()
        assert batch_cli.main(common + ["--fps", invalid_rate]) == 2
        assert "--fps must be a positive, finite AVI playback rate" in caplog.text
    assert batch_cli.main(common + ["--no-avi", "--dry-run"]) == 0


def _write_preset(path: Path, steps: list[dict]) -> Path:
    path.write_text(
        json.dumps({"schema_version": "1.0", "steps": steps}, indent=2),
        encoding="utf-8",
    )
    return path


_DISPLAY_RANGE = {
    "name": "bc_adjust",
    "enabled": True,
    "params": {"roi_x": 0, "roi_y": 0, "roi_width": 6, "roi_height": 6, "ref_slice": 0},
}


def test_avi_without_display_range_stops_before_any_task(
    tmp_path: Path, caplog, monkeypatch,
) -> None:
    """Missing or disabled Display range steps are rejected before discovery.

    Check the diagnostic, absence of the output folder, and absence of AVIs.
    """
    _make_layout_and_preset(tmp_path)
    no_range = _write_preset(tmp_path / "no_range.json", [
        {"name": "gaussian_blur", "enabled": True, "params": {"sigma": 1.0}},
    ])
    disabled_range = _write_preset(
        tmp_path / "disabled_range.json", [dict(_DISPLAY_RANGE, enabled=False)]
    )
    with_range = _write_preset(tmp_path / "with_range.json", [_DISPLAY_RANGE])

    discovered: list[str] = []
    original_discover = batch_cli.discover_three_level_tasks

    def recording_discover(*args, **kwargs):
        discovered.append("called")
        return original_discover(*args, **kwargs)

    monkeypatch.setattr(batch_cli, "discover_three_level_tasks", recording_discover)
    out_dir = tmp_path / "processed"
    common = [
        "--three-level-root", str(tmp_path), "--group", "set_A",
        "--output-tiff-dir", str(out_dir), "--fps", "30",
    ]

    for preset in (no_range, disabled_range):
        caplog.clear()
        assert batch_cli.main(["--preset", str(preset)] + common) == 2
        assert "requires an enabled Display range step" in caplog.text
        assert "use --no-avi" in caplog.text
    assert discovered == []
    assert not out_dir.exists()
    assert not list(tmp_path.rglob("*.avi"))

    # Missing --fps and a missing Display range step are reported together.
    caplog.clear()
    assert batch_cli.main(["--preset", str(no_range)] + common[:-2]) == 2
    assert "requires --fps" in caplog.text
    assert "requires an enabled Display range step" in caplog.text

    # Control cases: TIFF-only output needs no range step, and an enabled
    # step lets AVI output proceed to discovery.
    assert batch_cli.main(["--preset", str(no_range)] + common + ["--no-avi", "--dry-run"]) == 0
    assert batch_cli.main(["--preset", str(with_range)] + common + ["--dry-run"]) == 0
    assert discovered == ["called", "called"]


def test_avi_check_also_guards_the_explicit_input_list(
    tmp_path: Path, caplog, monkeypatch,
) -> None:
    """--inputs mode stops for the same reason before it looks at any input."""
    _make_layout_and_preset(tmp_path)
    no_range = _write_preset(tmp_path / "no_range.json", [
        {"name": "gaussian_blur", "enabled": True, "params": {"sigma": 1.0}},
    ])
    discovered: list[str] = []
    monkeypatch.setattr(
        batch_cli, "discover_from_paths",
        lambda *args, **kwargs: discovered.append("called") or [],
    )
    out_dir = tmp_path / "processed"
    inputs = [
        str(tmp_path / "set_A" / name / "tif") for name in ("series_a", "series_b")
    ]

    code = batch_cli.main([
        "--preset", str(no_range), "--inputs", *inputs,
        "--output-dir", str(out_dir), "--fps", "30",
    ])

    assert code == 2
    assert "requires an enabled Display range step" in caplog.text
    assert "use --no-avi" in caplog.text
    assert discovered == []
    assert not out_dir.exists()


# ============================================================
# Invalid inputs return exit code 2 without a captured traceback
# ============================================================

def _assert_no_traceback(caplog, capsys) -> None:
    captured = capsys.readouterr()
    for text in (caplog.text, captured.err, captured.out):
        assert "Traceback" not in text


def test_missing_three_level_root_stops_without_traceback(
    tmp_path: Path, caplog, capsys,
) -> None:
    preset = _make_layout_and_preset(tmp_path)
    missing = tmp_path / "no_such_root"

    code = batch_cli.main([
        "--preset", str(preset), "--three-level-root", str(missing),
        "--no-avi", "--dry-run",
    ])

    assert code == 2
    assert "Cannot build the task list" in caplog.text
    assert "Batch root is not a directory" in caplog.text
    _assert_no_traceback(caplog, capsys)


def test_output_name_collision_stops_without_traceback(
    tmp_path: Path, caplog, capsys,
) -> None:
    """Two series folders with the same name would share one output name."""
    preset = _make_layout_and_preset(tmp_path)
    other = tmp_path / "set_B" / "series_a" / "tif"
    other.mkdir(parents=True)
    tifffile.imwrite(str(other / "Img000000.tif"), np.ones((6, 6), dtype=np.float32))
    out_dir = tmp_path / "processed"

    code = batch_cli.main([
        "--preset", str(preset),
        "--inputs", str(tmp_path / "set_A" / "series_a" / "tif"), str(other),
        "--output-dir", str(out_dir), "--no-avi", "--dry-run",
    ])

    assert code == 2
    assert "Cannot build the task list" in caplog.text
    assert "Output path collision" in caplog.text
    assert not out_dir.exists()
    _assert_no_traceback(caplog, capsys)


@pytest.mark.parametrize(
    "content",
    [
        "this is not json",
        json.dumps(["not", "an", "object"]),
        json.dumps({"schema_version": "1.0", "steps": [
            {"name": "no_such_step", "enabled": True, "params": {}},
        ]}),
        json.dumps({"schema_version": "1.0", "steps": [
            {"enabled": True, "params": {}},
        ]}),
        json.dumps({"schema_version": "9.9", "steps": []}),
    ],
    ids=["not-json", "json-list", "unknown-step", "step-without-name", "unknown-schema"],
)
def test_unreadable_pipeline_file_stops_without_traceback(
    tmp_path: Path, caplog, capsys, monkeypatch, content: str,
) -> None:
    _make_layout_and_preset(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text(content, encoding="utf-8")
    discovered: list[str] = []
    monkeypatch.setattr(
        batch_cli, "discover_three_level_tasks",
        lambda *args, **kwargs: discovered.append("called") or [],
    )

    code = batch_cli.main([
        "--preset", str(bad), "--three-level-root", str(tmp_path),
        "--no-avi", "--dry-run",
    ])

    assert code == 2
    assert "Cannot read the pipeline file" in caplog.text
    assert "saved in the Image Processing window" in caplog.text
    assert discovered == []
    _assert_no_traceback(caplog, capsys)


def test_pipeline_path_that_is_a_folder_stops_without_traceback(
    tmp_path: Path, caplog, capsys,
) -> None:
    _make_layout_and_preset(tmp_path)
    folder = tmp_path / "preset_folder"
    folder.mkdir()

    code = batch_cli.main([
        "--preset", str(folder), "--three-level-root", str(tmp_path),
        "--no-avi", "--dry-run",
    ])

    assert code == 2
    assert "Cannot read the pipeline file" in caplog.text
    _assert_no_traceback(caplog, capsys)


@pytest.mark.parametrize(
    "content",
    [
        json.dumps({"subset_size": 21, "step_size": 10}),
        json.dumps({"schema_version": "1.0", "steps": []}),
        json.dumps({"schema_version": "1.0", "steps": [
            {"name": "gaussian_blur", "enabled": False, "params": {"sigma": 1.0}},
        ]}),
    ],
    ids=["analysis-preset", "no-steps", "all-disabled"],
)
def test_pipeline_without_enabled_step_stops_before_discovery(
    tmp_path: Path, caplog, capsys, monkeypatch, content: str,
) -> None:
    """Reject analysis presets and pipelines with no enabled processing step.

    Check that discovery is not called and the output folder is not created.
    """
    _make_layout_and_preset(tmp_path)
    empty = tmp_path / "empty.json"
    empty.write_text(content, encoding="utf-8")
    discovered: list[str] = []
    monkeypatch.setattr(
        batch_cli, "discover_three_level_tasks",
        lambda *args, **kwargs: discovered.append("called") or [],
    )
    out_dir = tmp_path / "processed"

    code = batch_cli.main([
        "--preset", str(empty), "--three-level-root", str(tmp_path),
        "--output-tiff-dir", str(out_dir), "--no-avi",
    ])

    assert code == 2
    assert "no enabled processing step" in caplog.text
    assert discovered == []
    assert not out_dir.exists()
    _assert_no_traceback(caplog, capsys)

    # With AVI output requested, the other requirements are reported in the
    # same run.
    caplog.clear()
    code = batch_cli.main(["--preset", str(empty), "--three-level-root", str(tmp_path)])
    assert code == 2
    assert "no enabled processing step" in caplog.text
    assert "requires --fps" in caplog.text
    assert "requires an enabled Display range step" in caplog.text
    assert discovered == []


def test_unwritable_log_path_stops_before_processing(
    tmp_path: Path, caplog, capsys,
) -> None:
    preset = _make_layout_and_preset(tmp_path)
    out_dir = tmp_path / "processed"
    common = [
        "--preset", str(preset), "--three-level-root", str(tmp_path),
        "--group", "set_A", "--filter", "series_", "--no-avi",
        "--output-tiff-dir", str(out_dir),
    ]
    missing_folder_log = tmp_path / "no_such_folder" / "batch.log"

    # A missing parent folder, and a folder given as the log file.
    for bad in (missing_folder_log, tmp_path):
        caplog.clear()
        assert batch_cli.main(common + ["--log", str(bad)]) == 2
        assert "Cannot write the log file" in caplog.text
    assert not out_dir.exists()
    _assert_no_traceback(caplog, capsys)

    # A dry run writes nothing, so it does not touch the log path.
    assert batch_cli.main(common + ["--dry-run", "--log", str(missing_folder_log)]) == 0
    assert not missing_folder_log.parent.exists()

    # A writable path still receives the per-task log.
    log = tmp_path / "batch.log"
    assert batch_cli.main(common + ["--log", str(log)]) == 0
    assert "Batch start" in log.read_text(encoding="utf-8")


def test_cli_serial_run_prints_frame_progress(tmp_path: Path, capsys) -> None:
    """The serial command reports the first and last frame of a three-frame series."""
    preset = _make_layout_and_preset(tmp_path)
    ret = batch_cli.main([
        "--preset", str(preset),
        "--three-level-root", str(tmp_path),
        "--group", "set_A", "--filter", "series_",
        "--no-avi", "--overwrite",
    ])
    assert ret == 0
    out = capsys.readouterr().out
    assert "frame 1/3" in out
    assert "frame 3/3" in out


def test_bg_path_replaces_the_flat_field_background(tmp_path: Path, capsys, caplog) -> None:
    """--bg-path on a Flat-field correction (I/I0) step divides by the new image.

    Up to 1.28.0 the override stopped with an AttributeError (the step had
    no ``invalidate_cache``).
    """
    _make_layout_and_preset(tmp_path)
    flat = tmp_path / "flat_field_4.tif"
    tifffile.imwrite(str(flat), np.full((6, 6), 4.0, dtype=np.float32))
    preset = _write_preset(tmp_path / "i0_only.json", [
        {"name": "i0_correction", "enabled": True,
         "params": {"bg_path": str(tmp_path / "not_this_one.tif").replace("\\", "/")}},
    ])
    out_dir = tmp_path / "processed"
    ret = batch_cli.main([
        "--preset", str(preset),
        "--three-level-root", str(tmp_path),
        "--group", "set_A", "--filter", "series_a",
        "--no-avi", "--overwrite",
        "--bg-path", str(flat),
        "--output-tiff-dir", str(out_dir),
    ])
    assert ret == 0
    _assert_no_traceback(caplog, capsys)
    source = np.stack([
        tifffile.imread(str(tmp_path / "set_A" / "series_a" / "tif" / f"Img{i:06d}.tif"))
        for i in range(3)
    ])
    result = tifffile.imread(str(out_dir / "series_a_edited_tif.tif"))
    np.testing.assert_allclose(result, source / 4.0, rtol=1e-6)


def test_cli_sigint_handler_sets_cancel_flag(tmp_path: Path, monkeypatch) -> None:
    """Direct handler calls set cancellation, then raise KeyboardInterrupt.

    Check the installed handler without sending an operating-system signal.
    """
    import signal

    preset = _make_layout_and_preset(tmp_path)
    captured: dict = {}

    def fake_run_batch(pipeline, tasks, **kwargs):
        captured["cancel"] = kwargs.get("cancel")
        captured["on_frame_progress"] = kwargs.get("on_frame_progress")
        return []

    monkeypatch.setattr(batch_cli, "run_batch", fake_run_batch)

    captured_handler: dict = {}

    def fake_signal(sig, handler):
        captured_handler["signum"] = sig
        captured_handler["handler"] = handler

    monkeypatch.setattr(batch_cli.signal, "signal", fake_signal)

    ret = batch_cli.main([
        "--preset", str(preset),
        "--three-level-root", str(tmp_path),
        "--group", "set_A", "--filter", "series_",
        "--no-avi",
    ])
    assert ret == 0
    assert captured_handler["signum"] == signal.SIGINT
    cancel = captured["cancel"]
    assert callable(cancel)
    assert cancel() is False, "cancel flag must start False"

    # Simulate a first Ctrl+C: flips the flag, does not raise.
    captured_handler["handler"](signal.SIGINT, None)
    assert cancel() is True

    # The second direct handler call raises KeyboardInterrupt.
    with pytest.raises(KeyboardInterrupt):
        captured_handler["handler"](signal.SIGINT, None)


def test_input_mode_options_are_not_silently_ignored(
    tmp_path: Path, caplog, capsys, monkeypatch,
) -> None:
    """Options of the other input mode stop the command before any discovery."""
    preset = _make_layout_and_preset(tmp_path)
    series = str(tmp_path / "set_A" / "series_a" / "tif")
    out_dir = str(tmp_path / "processed")
    discovered: list[str] = []
    monkeypatch.setattr(
        batch_cli, "discover_three_level_tasks",
        lambda *a, **k: discovered.append("root") or [],
    )
    monkeypatch.setattr(
        batch_cli, "discover_from_paths",
        lambda *a, **k: discovered.append("inputs") or [],
    )
    base = ["--preset", str(preset), "--no-avi", "--dry-run"]
    cases = [
        ([str(x) for x in ("--three-level-root", tmp_path, "--inputs", series,
                           "--output-dir", out_dir)],
         "not both"),
        ([str(x) for x in ("--three-level-root", tmp_path, "--inputs", series)],
         "not both"),
        ([str(x) for x in ("--three-level-root", tmp_path, "--output-dir", out_dir)],
         "--output-dir is only for --inputs"),
        (["--inputs", series, "--output-dir", out_dir, "--group", "set_A"],
         "only for --three-level-root"),
        (["--inputs", series, "--output-dir", out_dir, "--filter", "series_"],
         "only for --three-level-root"),
        (["--inputs", series, "--output-dir", out_dir, "--output-tiff-dir", out_dir],
         "only for --three-level-root"),
    ]
    for extra, text in cases:
        caplog.clear()
        assert batch_cli.main(base + extra) == 2, extra
        assert text in caplog.text, extra
    assert discovered == []
    assert not Path(out_dir).exists()
    _assert_no_traceback(caplog, capsys)


def test_missing_input_path_stops_before_any_task(
    tmp_path: Path, caplog, capsys,
) -> None:
    """A path that does not exist is an error, not a warning that skips it."""
    preset = _make_layout_and_preset(tmp_path)
    series = str(tmp_path / "set_A" / "series_a" / "tif")
    missing = str(tmp_path / "no_such_series")
    out_dir = tmp_path / "processed"

    code = batch_cli.main([
        "--preset", str(preset), "--inputs", series, missing,
        "--output-dir", str(out_dir), "--no-avi",
    ])

    assert code == 2
    assert "Input not found" in caplog.text
    assert missing in caplog.text
    assert series not in caplog.text
    assert not out_dir.exists()
    _assert_no_traceback(caplog, capsys)


def test_search_without_a_match_processes_nothing_and_returns_zero(
    tmp_path: Path, capsys,
) -> None:
    """An empty search is a normal run with nothing to do; the message says so."""
    preset = _make_layout_and_preset(tmp_path)
    out_dir = tmp_path / "processed"

    code = batch_cli.main([
        "--preset", str(preset), "--three-level-root", str(tmp_path),
        "--group", "set_A", "--filter", "no_such_series", "--no-avi",
        "--output-tiff-dir", str(out_dir),
    ])

    assert code == 0
    out = capsys.readouterr().out
    assert "Discovered 0 tasks" in out
    assert "No image sequences were found; nothing was processed." in out
    assert not out_dir.exists()


def test_cli_parallel_matches_serial(tmp_path: Path, monkeypatch) -> None:
    parallel_calls = []
    original_parallel = batch_cli.run_batch_parallel
    def observed_parallel(*args, **kwargs):
        parallel_calls.append(True)
        return original_parallel(*args, **kwargs)
    monkeypatch.setattr(batch_cli, "run_batch_parallel", observed_parallel)
    preset = _make_layout_and_preset(tmp_path)
    serial_dir = tmp_path / "serial_output"
    parallel_dir = tmp_path / "parallel_output"
    expected_files = {f"{series_name}_edited_tif.tif" for series_name in ("series_a", "series_b")}
    common = [
        "--preset", str(preset),
        "--three-level-root", str(tmp_path),
        "--group", "set_A", "--filter", "series_",
        "--no-avi", "--overwrite",
    ]

    # Serial
    ret = batch_cli.main(common + ["--output-tiff-dir", str(serial_dir)])
    assert ret == 0
    assert {path.name for path in serial_dir.glob("*.tif")} == expected_files
    serial = {
        name: tifffile.imread(str(serial_dir / name))
        for name in expected_files
    }
    assert all(values.shape == (3, 6, 6) for values in serial.values())
    assert all(np.isfinite(values).all() for values in serial.values())

    # Parallel (2 workers x 2 tasks -> parallel path triggers)
    ret = batch_cli.main(common + [
        "--max-workers", "2", "--output-tiff-dir", str(parallel_dir),
    ])
    assert ret == 0
    assert parallel_calls == [True]
    assert {path.name for path in parallel_dir.glob("*.tif")} == expected_files
    for name in expected_files:
        par = tifffile.imread(str(parallel_dir / name))
        np.testing.assert_array_equal(par, serial[name])


# ============================================================
# Cancellation exit code
# ============================================================

def _capture_sigint_handler(monkeypatch) -> dict:
    """Replace signal registration so a test can send the first Ctrl+C itself."""
    installed: dict = {}
    monkeypatch.setattr(
        batch_cli.signal, "signal",
        lambda _sig, handler: installed.update(handler=handler),
    )
    return installed


def test_cancelled_serial_run_returns_the_cancel_exit_code(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    import signal
    from src.preprocess.batch import BatchResult

    preset = _make_layout_and_preset(tmp_path)
    installed = _capture_sigint_handler(monkeypatch)

    def fake_run_batch(_pipeline, tasks, **_kwargs):
        installed["handler"](signal.SIGINT, None)  # the first Ctrl+C
        return [
            BatchResult(task=t, status="cancelled", message="not started (cancelled)")
            for t in tasks
        ]

    monkeypatch.setattr(batch_cli, "run_batch", fake_run_batch)
    code = batch_cli.main([
        "--preset", str(preset), "--three-level-root", str(tmp_path),
        "--group", "set_A", "--filter", "series_", "--no-avi",
    ])

    out = capsys.readouterr().out
    assert code == batch_cli.EXIT_CANCELLED == 130
    assert "cancelled=2" in out
    # A serial run has a result for every task, so the parallel-mode note is absent.
    assert "Tasks already running" not in out


def test_cancelled_results_never_return_success(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    """A run whose results are all cancelled is not a success."""
    from src.preprocess.batch import BatchResult

    preset = _make_layout_and_preset(tmp_path)

    def fake_run_batch(_pipeline, tasks, **_kwargs):
        return [BatchResult(task=t, status="cancelled", message="") for t in tasks]

    monkeypatch.setattr(batch_cli, "run_batch", fake_run_batch)
    code = batch_cli.main([
        "--preset", str(preset), "--three-level-root", str(tmp_path),
        "--group", "set_A", "--filter", "series_", "--no-avi",
    ])

    assert code == batch_cli.EXIT_CANCELLED
    assert "[cancel] Cancelled:" in capsys.readouterr().out


def test_cancelled_parallel_run_reports_tasks_without_a_result(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    import signal
    from src.preprocess.batch import BatchResult

    preset = _make_layout_and_preset(tmp_path)
    installed = _capture_sigint_handler(monkeypatch)

    def fake_run_batch_parallel(_pipeline, tasks, **_kwargs):
        installed["handler"](signal.SIGINT, None)
        # Only the first of two tasks was collected before cancellation.
        return [BatchResult(task=tasks[0], status="ok", message="")]

    monkeypatch.setattr(batch_cli, "run_batch_parallel", fake_run_batch_parallel)
    code = batch_cli.main([
        "--preset", str(preset), "--three-level-root", str(tmp_path),
        "--group", "set_A", "--filter", "series_", "--no-avi", "--max-workers", "2",
    ])

    out = capsys.readouterr().out
    assert code == batch_cli.EXIT_CANCELLED
    assert "1 of 2 requested tasks have a result" in out
    # Only a parallel run can leave a finished task uncounted, so the note is shown.
    assert "Tasks already running in parallel mode" in out


def test_exit_codes_without_cancellation_are_unchanged(
    tmp_path: Path, monkeypatch,
) -> None:
    from src.preprocess.batch import BatchResult

    preset = _make_layout_and_preset(tmp_path)
    args = [
        "--preset", str(preset), "--three-level-root", str(tmp_path),
        "--group", "set_A", "--filter", "series_", "--no-avi",
    ]
    status = {"value": "ok"}

    def fake_run_batch(_pipeline, tasks, **_kwargs):
        return [BatchResult(task=t, status=status["value"], message="") for t in tasks]

    monkeypatch.setattr(batch_cli, "run_batch", fake_run_batch)
    assert batch_cli.main(args) == 0
    status["value"] = "failed"
    assert batch_cli.main(args) == 1
