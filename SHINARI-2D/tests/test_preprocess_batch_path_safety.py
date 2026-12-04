"""Dedicated path-safety tests for preprocessing batch discovery/execution."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import tifffile
from src.preprocess.batch import (
    BatchTask,
    discover_subfolders_with_tifs,
    run_batch,
    validate_batch_task_paths,
)
from src.preprocess.output_transaction import OutputTransaction

# ---------------------------------------------------------------------------
# Cross-parent grouped transactions (external TIFF destination + AVI)
# ---------------------------------------------------------------------------


def test_grouped_transactions_publish_and_roll_back_across_parents(tmp_path):
    """Check publication and cleanup for outputs in two parent directories.

    An exception before commit leaves the previously published files intact.
    """
    from src.preprocess.batch import _GroupedOutputTransactions

    tiff_parent = tmp_path / "external_tiff"
    avi_parent = tmp_path / "experiment"
    tiff_parent.mkdir()
    avi_parent.mkdir()
    tiff_out = tiff_parent / "run_edited_tif.tif"
    avi_out = avi_parent / "run_edited.avi"
    tiff_out.write_bytes(b"old-tiff")
    avi_out.write_bytes(b"old-avi")

    with _GroupedOutputTransactions([tiff_out, avi_out]) as grouped:
        grouped.staged_path(tiff_out).write_bytes(b"new-tiff")
        grouped.staged_path(avi_out).write_bytes(b"new-avi")
        grouped.commit()

    assert tiff_out.read_bytes() == b"new-tiff"
    assert avi_out.read_bytes() == b"new-avi"
    assert not list(tiff_parent.glob(".shinari-output-transaction-*"))
    assert not list(avi_parent.glob(".shinari-output-transaction-*"))

    class _Boom(RuntimeError):
        pass

    try:
        with _GroupedOutputTransactions([tiff_out, avi_out]) as grouped:
            grouped.staged_path(tiff_out).write_bytes(b"never-tiff")
            grouped.staged_path(avi_out).write_bytes(b"never-avi")
            raise _Boom()
    except _Boom:
        pass

    assert tiff_out.read_bytes() == b"new-tiff"
    assert avi_out.read_bytes() == b"new-avi"
    assert not list(tiff_parent.glob(".shinari-output-transaction-*"))
    assert not list(avi_parent.glob(".shinari-output-transaction-*"))





def test_grouped_transactions_restore_every_parent_when_second_publish_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later publish failure must restore earlier output parents too."""

    from src.preprocess.batch import _GroupedOutputTransactions

    first_parent = tmp_path / "first"
    second_parent = tmp_path / "second"
    first_parent.mkdir()
    second_parent.mkdir()
    first_output = first_parent / "result.tif"
    second_output = second_parent / "result.avi"
    first_output.write_bytes(b"old-first")
    second_output.write_bytes(b"old-second")

    original_publish_pending = OutputTransaction.publish_pending
    publish_count = 0

    def fail_second_publish(transaction: OutputTransaction) -> None:
        nonlocal publish_count
        publish_count += 1
        if publish_count == 2:
            raise OSError("injected second-parent publish failure")
        original_publish_pending(transaction)

    monkeypatch.setattr(
        OutputTransaction,
        "publish_pending",
        fail_second_publish,
    )

    with pytest.raises(OSError, match="second-parent publish failure"):
        with _GroupedOutputTransactions(
            [first_output, second_output]
        ) as grouped:
            grouped.staged_path(first_output).write_bytes(b"new-first")
            grouped.staged_path(second_output).write_bytes(b"new-second")
            grouped.commit()

    assert publish_count == 2  # the first parent was published, then the second failed
    assert first_output.read_bytes() == b"old-first"
    assert second_output.read_bytes() == b"old-second"
    assert not list(first_parent.glob(".shinari-output-transaction-*"))
    assert not list(second_parent.glob(".shinari-output-transaction-*"))


@pytest.mark.parametrize("relation", ["same", "output-child", "output-parent"])
def test_all_input_output_equal_and_parent_child_relations_are_rejected(
    tmp_path: Path,
    relation: str,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    if relation == "same":
        output = source
    elif relation == "output-child":
        output = source / "processed"
    else:
        output = tmp_path

    task = BatchTask(name=relation, input_path=source, output_tiff_folder=output)
    with pytest.raises(ValueError, match="Unsafe batch path overlap"):
        validate_batch_task_paths([task])


def test_every_output_is_checked_against_every_tasks_input(tmp_path: Path) -> None:
    first_input = tmp_path / "first_input"
    second_input = tmp_path / "second_input"
    first_input.mkdir()
    second_input.mkdir()
    tasks = [
        BatchTask(
            name="first",
            input_path=first_input,
            output_tiff_folder=second_input / "nested-output",
        ),
        BatchTask(
            name="second",
            input_path=second_input,
            output_tiff=tmp_path / "safe-second.tif",
        ),
    ]

    with pytest.raises(ValueError, match="task 'second'"):
        validate_batch_task_paths(tasks)


def test_parent_child_outputs_are_rejected_across_tasks(tmp_path: Path) -> None:
    tasks = [
        BatchTask(
            name="first",
            input_path=tmp_path / "input-a",
            output_tiff_folder=tmp_path / "outputs",
        ),
        BatchTask(
            name="second",
            input_path=tmp_path / "input-b",
            output_tiff=tmp_path / "outputs" / "nested.tif",
        ),
    ]

    with pytest.raises(ValueError, match="Unsafe batch output overlap"):
        validate_batch_task_paths(tasks)


@pytest.mark.parametrize("recursive", [False, True])
def test_discovery_rejects_an_output_that_is_another_discovered_input(
    tmp_path: Path, recursive: bool,
) -> None:
    root = tmp_path / "inputs"
    root.mkdir()
    for folder_name in ("sample", "sample_processed"):
        folder = root / folder_name
        folder.mkdir()
        tifffile.imwrite(
            str(folder / "Img000000.tif"),
            np.zeros((2, 2), dtype=np.uint8),
        )

    with pytest.raises(ValueError, match="Unsafe batch path overlap"):
        discover_subfolders_with_tifs(root, root, recursive=recursive)


def test_execution_records_unsupported_input_failure_with_cross_parent_outputs(
    tmp_path: Path,
) -> None:
    """Check that cross-parent paths reach per-task failure handling.

    The input path has no supported extension, so loading fails and the task is reported as failed
    instead of being rejected for its output parents. This case does not exercise successful preprocessing.
    """

    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    task = BatchTask(
        name="cross-parent",
        input_path=tmp_path / "missing-input",
        output_tiff=tmp_path / "one" / "result.tif",
        output_avi=tmp_path / "two" / "result.avi",
    )

    results = run_batch(object(), [task], overwrite=True)  # type: ignore[arg-type]

    assert [result.status for result in results] == ["failed"]
    assert "different parent directories" not in (results[0].message or "")
    assert (results[0].message or "").startswith("load: ")


def test_path_validation_resolves_each_path_once(tmp_path: Path, monkeypatch) -> None:
    """Validation cost must grow linearly with the number of tasks."""
    import src.preprocess.batch as batch_module

    tasks = [
        BatchTask(
            name=f"series_{index}",
            input_path=tmp_path / "in" / f"series_{index}",
            output_tiff=tmp_path / "out" / f"series_{index}.tif",
            output_avi=tmp_path / "out" / f"series_{index}.avi",
        )
        for index in range(40)
    ]
    calls = []
    original = batch_module._canonical_path

    def counting(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(batch_module, "_canonical_path", counting)
    validate_batch_task_paths(tasks)
    # One input, two outputs, and two parent checks per task.
    assert len(calls) <= 5 * len(tasks)


@pytest.mark.parametrize("recursive", [False, True])
@pytest.mark.parametrize("output_relation", ["same", "ancestor"])
def test_discovery_retains_input_with_same_or_ancestor_output_root(tmp_path, recursive, output_relation):
    root = tmp_path / "inputs"
    source = root / "sample"
    source.mkdir(parents=True)
    tifffile.imwrite(source / "Img000000.tif", np.zeros((2, 2), dtype=np.uint8))
    output = root if output_relation == "same" else tmp_path
    tasks = discover_subfolders_with_tifs(root, output, recursive=recursive)
    assert len(tasks) == 1
    assert tasks[0].input_path == source
    assert tasks[0].output_tiff_folder == output / "sample_processed"
    validate_batch_task_paths(tasks)
