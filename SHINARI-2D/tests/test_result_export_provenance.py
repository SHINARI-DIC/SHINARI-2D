from __future__ import annotations

import csv
import errno
import json
import multiprocessing
import os
import queue
import time
import traceback
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import pytest

from src.core.dic_engine import (
    DICParameters,
    DICResult,
)
from src.core.io_handler import (
    ResultExportContext,
    ResultExporter,
)


@contextmanager
def _observe_real_lock_contention(contended):
    """Observe an actual OS refusal without replacing its lock protection."""
    if os.name == "nt":
        import msvcrt

        original = msvcrt.locking

        def observed(fd, operation, nbytes):
            try:
                return original(fd, operation, nbytes)
            except OSError as exc:
                if operation == msvcrt.LK_NBLCK and exc.errno in (
                    errno.EACCES, errno.EAGAIN, errno.EDEADLK,
                ):
                    contended.set()
                raise

        module, attribute = msvcrt, "locking"
    else:
        import fcntl

        original = fcntl.flock

        def observed(fd, operation):
            if operation == fcntl.LOCK_EX:
                # The product's POSIX call blocks, so first make a real
                # nonblocking attempt on the same descriptor to observe denial.
                try:
                    original(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN):
                        raise
                    contended.set()
            return original(fd, operation)

        module, attribute = fcntl, "flock"
    setattr(module, attribute, observed)
    try:
        yield
    finally:
        setattr(module, attribute, original)


def _cross_process_export(
    directory: str,
    payload: bytes,
    label: str,
    entered,
    release,
    hold_lock: bool,
    ready,
    begin,
    contended,
    error_path,
) -> None:
    """Spawn-safe helper: ready marks setup completion; entered marks the writer
    reached while holding the export lock."""
    phase = "imports"
    try:
        import src.core.io_handler as io_handler

        target = Path(directory) / "shared.csv"

        def _writer(temp_path: Path) -> None:
            entered.put(label)
            # The parent's 10-second phase budgets decide test success. This
            # longer emergency bound only prevents an orphan if the parent dies.
            if hold_lock and not release.wait(timeout=45.0):
                raise TimeoutError("parent did not release first export")
            temp_path.write_bytes(payload)

        observer = (
            _observe_real_lock_contention(contended)
            if contended is not None else nullcontext()
        )
        with observer:
            phase = "ready, waiting for parent start"
            ready.set()
            if not begin.wait(timeout=45.0):
                raise TimeoutError("parent did not start prepared export")
            phase = "export lock/staging/commit"
            io_handler._atomic_write_file_set([(target, _writer)])
    except BaseException:
        # One file per child stays readable even if that child is terminated.
        # Do not read a multiprocessing.Queue after killing a possible producer:
        # a partial pipe message can block even get_nowait().
        try:
            Path(error_path).write_text(
                f"{label}: {phase}\n{traceback.format_exc()}", encoding="utf-8"
            )
        except OSError:
            pass
        raise


def _crash_export_after_backup(directory: str) -> None:
    """Terminate after moving the old destination into its journaled backup."""
    import src.core.io_handler as io_handler

    target = Path(directory) / "recover.csv"
    real_replace = io_handler.os.replace

    def _replace_then_crash(source, destination):
        result = real_replace(source, destination)
        if Path(destination).suffix == ".bak":
            os._exit(91)
        return result

    io_handler.os.replace = _replace_then_crash
    io_handler._atomic_write_file_set([
        (target, lambda temp_path: temp_path.write_bytes(b"new generation"))
    ])


def _result(
    *, strain_from_affine: bool = False, backend: str = "synthetic",
) -> DICResult:
    shape = (2, 2)
    zeros = np.zeros(shape, dtype=np.float64)
    affine = np.full(shape, 0.01, dtype=np.float64)
    return DICResult(
        displacements=np.zeros(shape + (2,), dtype=np.float64),
        correlation=np.ones(shape, dtype=np.float64),
        exx=zeros.copy(),
        eyy=zeros.copy(),
        exy=zeros.copy(),
        grid_x=np.array([[0.0, 1.0], [0.0, 1.0]]),
        grid_y=np.array([[0.0, 0.0], [1.0, 1.0]]),
        backend=backend,
        affine_dudx=affine.copy() if strain_from_affine else None,
        affine_dudy=zeros.copy() if strain_from_affine else None,
        affine_dvdx=zeros.copy() if strain_from_affine else None,
        affine_dvdy=affine.copy() if strain_from_affine else None,
        strain_from_affine=strain_from_affine,
    )


def test_context_maps_standard_and_custom_reference_frames():
    standard = ResultExportContext(
        source_frame_start=100, source_frame_step=5, first_rel_idx=1,
    )
    custom = ResultExportContext(
        source_frame_start=100, source_frame_step=5, first_rel_idx=0,
    )

    np.testing.assert_array_equal(standard.source_frames(2), [105, 110])
    np.testing.assert_array_equal(custom.source_frames(2), [100, 105])


def test_csv_npz_include_frame_time_measure_source_and_snapshot(tmp_path):
    results = [_result(), _result()]
    params = DICParameters(
        method="TplMatch", subset_size=21, step_size=5,
        strain_source="icgn_affine",
    )
    context = ResultExportContext(
        source_frame_start=100,
        source_frame_step=5,
        first_rel_idx=1,
        strain_measure="green_lagrange",
        analysis_strain_measure="engineering",
        analysis_strain_source="icgn_affine",
        export_strain_source="grid_displacement",
        postprocess_state="raw",
        analysis_preset={
            "method": "TplMatch", "subset_size": 21,
            "frame_start": 100, "frame_step": 5,
        },
    )
    exporter = ResultExporter(str(tmp_path))

    csv_path = exporter.to_csv(results, fps=1000.0, export_context=context)
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["frame"]) for row in rows] == [0, 1]
    np.testing.assert_allclose([float(row["time_s"]) for row in rows], [0.0, 0.005])
    assert [int(row["source_frame"]) for row in rows] == [105, 110]
    np.testing.assert_allclose(
        [float(row["source_time_s"]) for row in rows], [0.105, 0.110]
    )
    assert {row["strain_measure"] for row in rows} == {"green_lagrange"}
    assert {row["strain_source"] for row in rows} == {"grid_displacement"}

    npz_path = exporter.to_numpy(
        results, params=params, fps=1000.0, export_context=context,
    )
    with np.load(npz_path) as data:
        np.testing.assert_array_equal(data["source_frame"], [105, 110])
        np.testing.assert_allclose(data["source_time_s"], [0.105, 0.110])
    meta = json.loads(npz_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["method"] == "TplMatch"
    assert meta["frame_mapping"] == {
        "index_base": 0,
        "source_frame_start": 100,
        "source_frame_step": 5,
        "first_rel_idx": 1,
    }
    assert meta["strain"]["measure"] == "green_lagrange"
    assert meta["strain"]["analysis_source"] == "icgn_affine"
    assert meta["strain"]["export_source"] == "grid_displacement"
    assert meta["analysis_preset"]["subset_size"] == 21


def test_legacy_calls_keep_original_schema_and_time(tmp_path):
    results = [_result(), _result()]
    exporter = ResultExporter(str(tmp_path))

    csv_path = exporter.to_csv(results, filename="legacy.csv", fps=1000.0)
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert "source_frame" not in rows[0]
    np.testing.assert_allclose([float(row["time_s"]) for row in rows], [0.0, 0.001])

    npz_path = exporter.to_numpy(results, filename="legacy.npz")
    with np.load(npz_path) as data:
        assert "source_frame" not in data.files
        assert "source_time_s" not in data.files
    assert not npz_path.with_suffix(".json").exists()


def test_single_csv_write_failure_preserves_old_file_and_cleans_temp(
    tmp_path, monkeypatch,
):
    target = tmp_path / "existing.csv"
    old_bytes = b"old,csv\r\n1,2\r\n"
    target.write_bytes(old_bytes)
    exporter = ResultExporter(str(tmp_path))

    def _fail_after_partial_write(temp_path, *_args, **_kwargs):
        temp_path.write_bytes(b"partial new csv")
        raise OSError("injected disk write failure")

    monkeypatch.setattr(
        ResultExporter,
        "_write_csv_file",
        staticmethod(_fail_after_partial_write),
    )

    with pytest.raises(OSError, match="injected disk write failure"):
        exporter.to_csv([_result()], filename=target.name)

    assert target.read_bytes() == old_bytes
    assert not list(tmp_path.glob(".shinari-export-*"))


def test_csv_npz_json_commit_failure_rolls_back_complete_old_generation(
    tmp_path, monkeypatch,
):
    import src.core.io_handler as io_handler

    csv_path = tmp_path / "bundle.csv"
    npz_path = tmp_path / "bundle.npz"
    json_path = tmp_path / "bundle.json"
    old_files = {
        csv_path: b"old csv generation",
        npz_path: b"old npz generation",
        json_path: b'{"generation": "old"}',
    }
    for path, content in old_files.items():
        path.write_bytes(content)

    real_replace = io_handler.os.replace
    failure_injected = False

    def _fail_new_json_install(source, destination):
        nonlocal failure_injected
        source_path = Path(source)
        destination_path = Path(destination)
        if (
            not failure_injected
            and destination_path == json_path
            and ".tmp" in source_path.name
            and source_path.suffix == json_path.suffix
        ):
            failure_injected = True
            raise PermissionError("injected JSON replace failure")
        return real_replace(source, destination)

    monkeypatch.setattr(io_handler.os, "replace", _fail_new_json_install)
    exporter = ResultExporter(str(tmp_path))

    with pytest.raises(PermissionError, match="injected JSON replace failure"):
        exporter.to_csv_and_numpy(
            [_result()],
            csv_filename=csv_path.name,
            npz_filename=npz_path.name,
            params=DICParameters(),
            export_context=ResultExportContext(),
        )

    assert failure_injected
    for path, content in old_files.items():
        assert path.read_bytes() == content
    assert not list(tmp_path.glob(".shinari-export-*"))


def test_csv_npz_json_failure_without_old_files_leaves_no_partial_generation(
    tmp_path, monkeypatch,
):
    import src.core.io_handler as io_handler

    csv_path = tmp_path / "new.csv"
    npz_path = tmp_path / "new.npz"
    json_path = tmp_path / "new.json"
    real_replace = io_handler.os.replace
    failure_injected = False

    def _fail_new_npz_install(source, destination):
        nonlocal failure_injected
        source_path = Path(source)
        destination_path = Path(destination)
        if (
            not failure_injected
            and destination_path == npz_path
            and ".tmp" in source_path.name
            and source_path.suffix == npz_path.suffix
        ):
            failure_injected = True
            raise PermissionError("injected NPZ replace failure")
        return real_replace(source, destination)

    monkeypatch.setattr(io_handler.os, "replace", _fail_new_npz_install)
    exporter = ResultExporter(str(tmp_path))

    with pytest.raises(PermissionError, match="injected NPZ replace failure"):
        exporter.to_csv_and_numpy(
            [_result()],
            csv_filename=csv_path.name,
            npz_filename=npz_path.name,
            params=DICParameters(),
        )

    assert failure_injected
    assert not csv_path.exists()
    assert not npz_path.exists()
    assert not json_path.exists()
    assert not list(tmp_path.glob(".shinari-export-*"))


def test_numpy_without_metadata_removes_stale_sidecar_with_npz_commit(tmp_path):
    npz_path = tmp_path / "legacy.npz"
    sidecar = tmp_path / "legacy.json"
    sidecar.write_text('{"stale": true}', encoding="utf-8")

    exporter = ResultExporter(str(tmp_path))
    exporter.to_numpy([_result()], filename=npz_path.name)

    assert npz_path.exists()
    assert not sidecar.exists()
    assert not list(tmp_path.glob(".shinari-export-*"))


def test_destination_set_lock_serializes_independent_processes(tmp_path):
    """A second process cannot stage or replace the same destination set."""
    context = multiprocessing.get_context("spawn")
    entered = context.Queue()
    errors = [tmp_path / "child-first-error.txt", tmp_path / "child-second-error.txt"]
    release = context.Event()
    ready = [context.Event(), context.Event()]
    ready_observed = [False, False]
    begin = [context.Event(), context.Event()]
    contended = context.Event()
    first = context.Process(
        target=_cross_process_export,
        args=(str(tmp_path), b"first", "first", entered, release, True,
              ready[0], begin[0], None, errors[0]),
    )
    second = context.Process(
        target=_cross_process_export,
        args=(str(tmp_path), b"second", "second", entered, release, False,
              ready[1], begin[1], contended, errors[1]),
    )
    phase = "prepare both spawned children (shared 30-second deadline)"
    failure = None
    try:
        # Import/startup time is not evidence of exclusion. Prepare both children
        # before either is permitted to enter the actual export transaction.
        deadline = time.monotonic() + 30.0
        first.start()
        second.start()
        for index, signal in enumerate(ready):
            ready_observed[index] = signal.wait(max(0.0, deadline - time.monotonic()))
            assert ready_observed[index], phase
        assert time.monotonic() <= deadline, phase

        phase = "first writer entry (10 seconds)"
        begin[0].set()
        assert entered.get(timeout=10.0) == "first"

        phase = "second real OS lock contention (9.5 seconds)"
        begin[1].set()
        assert contended.wait(timeout=9.5), "no evidence of actual OS lock contention"
        phase = "second writer must stay excluded while first holds lock (0.5 seconds)"
        with pytest.raises(queue.Empty):
            entered.get(timeout=0.5)

        phase = "second writer entry after release (10 seconds)"
        release.set()
        assert entered.get(timeout=10.0) == "second"
        phase = "both child processes exit successfully (10 seconds each)"
        first.join(timeout=10.0)
        second.join(timeout=10.0)

        assert first.exitcode == 0
        assert second.exitcode == 0
        phase = "final generation and cleanup"
        assert (tmp_path / "shared.csv").read_bytes() == b"second"
        assert not list(tmp_path.glob(".shinari-export-*"))
    except BaseException as exc:
        failure = exc
    finally:
        for signal in begin:
            signal.set()
        release.set()
        for process in (first, second):
            if process.pid is None:
                continue
            process.join(timeout=1.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
    if failure is not None:
        if isinstance(failure, (KeyboardInterrupt, SystemExit)):
            raise failure
        details = [path.read_text(encoding="utf-8", errors="replace")
                   for path in errors if path.exists()]
        statuses = [
            {"pid": process.pid, "exitcode": process.exitcode,
             "alive": process.is_alive(), "ready_observed": observed}
            for process, observed in zip((first, second), ready_observed)
        ]
        raise AssertionError(
            f"export exclusion failed during {phase}; children={statuses}; "
            f"child_errors={details}"
        ) from failure


def test_prepared_journal_restores_backup_after_process_termination(
    tmp_path, monkeypatch,
):
    """The next export rolls back a process killed during destination swap."""
    target = tmp_path / "recover.csv"
    old_bytes = b"recoverable old generation"
    target.write_bytes(old_bytes)
    context = multiprocessing.get_context("spawn")
    process = context.Process(
        target=_crash_export_after_backup,
        args=(str(tmp_path),),
    )
    process.start()
    process.join(timeout=15.0)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5.0)
        pytest.fail("crash-injection export did not terminate")

    assert process.exitcode == 91
    assert not target.exists()
    assert list(tmp_path.glob(".shinari-export-journal-*.json"))
    assert list(tmp_path.glob(".shinari-export-*.bak"))

    def _fail_new_export(temp_path, *_args, **_kwargs):
        temp_path.write_bytes(b"partial retry")
        raise OSError("injected retry failure")

    monkeypatch.setattr(
        ResultExporter,
        "_write_csv_file",
        staticmethod(_fail_new_export),
    )
    with pytest.raises(OSError, match="injected retry failure"):
        ResultExporter(str(tmp_path)).to_csv(
            [_result()], filename=target.name
        )

    assert target.read_bytes() == old_bytes
    assert not list(tmp_path.glob(".shinari-export-*"))


def test_existing_directory_is_rejected_as_export_target(tmp_path):
    target = tmp_path / "results.csv"
    target.mkdir()
    marker = target / "keep.txt"
    marker.write_bytes(b"user directory")

    with pytest.raises(ValueError, match="通常ファイル"):
        ResultExporter(str(tmp_path)).to_csv(
            [_result()], filename=target.name
        )

    assert target.is_dir()
    assert marker.read_bytes() == b"user directory"
    assert not list(tmp_path.glob(".shinari-export-*"))
