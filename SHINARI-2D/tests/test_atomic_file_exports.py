import os
import stat
from pathlib import Path

import pytest

from src.core.io_handler import (
    atomic_write_file_set,
    snapshot_export_destinations,
)


def test_atomic_export_keeps_the_real_extension_on_staged_video(tmp_path: Path):
    target = tmp_path / "movie.avi"
    target.write_bytes(b"old movie")
    staged_names = []

    def write_video(staged: Path) -> None:
        staged_names.append(staged.name)
        assert staged.suffix == ".avi"
        staged.write_bytes(b"complete new movie")

    atomic_write_file_set([(target, write_video)])

    assert target.read_bytes() == b"complete new movie"
    assert staged_names and ".tmp.avi" in staged_names[0]
    assert not list(tmp_path.glob(".shinari-export-*"))


def test_keyboard_interrupt_preserves_existing_destination(tmp_path: Path):
    target = tmp_path / "movie.avi"
    target.write_bytes(b"old movie")

    def interrupt_after_partial_write(staged: Path) -> None:
        staged.write_bytes(b"partial movie")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        atomic_write_file_set([(target, interrupt_after_partial_write)])

    assert target.read_bytes() == b"old movie"
    assert not list(tmp_path.glob(".shinari-export-*"))


def test_multifile_export_failure_keeps_the_complete_old_generation(
    tmp_path: Path,
):
    first = tmp_path / "results.csv"
    second = tmp_path / "results.npz"
    first.write_bytes(b"old csv")
    second.write_bytes(b"old npz")

    def write_csv(staged: Path) -> None:
        staged.write_bytes(b"new csv")

    def fail_npz(staged: Path) -> None:
        staged.write_bytes(b"partial npz")
        raise OSError("injected failure")

    with pytest.raises(OSError, match="injected failure"):
        atomic_write_file_set([(first, write_csv), (second, fail_npz)])

    assert first.read_bytes() == b"old csv"
    assert second.read_bytes() == b"old npz"
    assert not list(tmp_path.glob(".shinari-export-*"))


def test_export_rejects_destination_created_after_confirmation(tmp_path: Path):
    target = tmp_path / "results.npz"
    target.write_bytes(b"externally synchronized data")
    writer_called = False

    def write_npz(staged: Path) -> None:
        nonlocal writer_called
        writer_called = True
        staged.write_bytes(b"new npz")

    with pytest.raises(RuntimeError, match="保存確認後"):
        atomic_write_file_set(
            [(target, write_npz)],
            expected_existing_paths=(),
        )

    assert not writer_called
    assert target.read_bytes() == b"externally synchronized data"
    assert not list(tmp_path.glob(".shinari-export-*"))


def test_export_preserves_unapproved_sibling_created_during_staging(
    tmp_path: Path,
):
    first = tmp_path / "results.csv"
    second = tmp_path / "results.npz"

    def write_csv(staged: Path) -> None:
        staged.write_bytes(b"new csv")
        second.write_bytes(b"externally synchronized npz")

    def write_npz(staged: Path) -> None:
        staged.write_bytes(b"new npz")

    with pytest.raises(RuntimeError, match="保存確認後"):
        atomic_write_file_set(
            [(first, write_csv), (second, write_npz)],
            expected_existing_paths=(),
        )

    assert not first.exists()
    assert second.read_bytes() == b"externally synchronized npz"
    assert not list(tmp_path.glob(".shinari-export-*"))


def test_export_rejects_existing_file_changed_after_confirmation(tmp_path: Path):
    target = tmp_path / "results.npz"
    target.write_bytes(b"approved old generation")
    snapshots = snapshot_export_destinations((target,))
    target.write_bytes(b"externally synchronized replacement")
    writer_called = False

    def write_npz(staged: Path) -> None:
        nonlocal writer_called
        writer_called = True
        staged.write_bytes(b"new npz")

    with pytest.raises(RuntimeError, match="保存確認後"):
        atomic_write_file_set(
            [(target, write_npz)],
            expected_destination_snapshots=snapshots,
        )

    assert not writer_called
    assert target.read_bytes() == b"externally synchronized replacement"
    assert not list(tmp_path.glob(".shinari-export-*"))


def test_rollback_conflict_preserves_external_target_and_old_backup(
    tmp_path: Path,
    monkeypatch,
):
    import src.core.io_handler as io_handler

    target = tmp_path / "results.csv"
    target.write_bytes(b"old approved generation")
    real_replace = io_handler.os.replace
    conflict_injected = False

    def inject_external_file_after_backup(source, destination):
        nonlocal conflict_injected
        source_path = Path(source)
        destination_path = Path(destination)
        result = real_replace(source_path, destination_path)
        if (
            not conflict_injected
            and source_path == target
            and destination_path.suffix == ".bak"
        ):
            conflict_injected = True
            target.write_bytes(b"external synchronized generation")
        return result

    monkeypatch.setattr(
        io_handler.os,
        "replace",
        inject_external_file_after_backup,
    )

    with pytest.raises(RuntimeError, match="自動復元できません"):
        atomic_write_file_set(
            [(target, lambda staged: staged.write_bytes(b"new generation"))]
        )

    assert conflict_injected
    assert target.read_bytes() == b"external synchronized generation"
    backups = list(tmp_path.glob(".shinari-export-*.bak"))
    journals = list(tmp_path.glob(".shinari-export-journal-*.json"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == b"old approved generation"
    assert len(journals) == 1

    monkeypatch.setattr(io_handler.os, "replace", real_replace)
    with pytest.raises(RuntimeError, match="自動復元できません"):
        atomic_write_file_set(
            [(target, lambda staged: staged.write_bytes(b"later generation"))]
        )

    assert target.read_bytes() == b"external synchronized generation"
    assert backups[0].read_bytes() == b"old approved generation"
    assert journals[0].exists()


def test_folder_loader_names_the_unreadable_image_instead_of_skipping(
    tmp_path: Path,
):
    """Raise an error naming an unreadable frame before yielding later frames."""
    import numpy as np
    import cv2

    from src.core.io_handler import ImageLoader

    folder = tmp_path / "frames"
    folder.mkdir()
    good = (np.random.default_rng(0).random((8, 8)) * 255).astype("uint8")
    cv2.imwrite(str(folder / "frame_000.png"), good)
    (folder / "frame_001.png").write_bytes(b"this is not an image")
    cv2.imwrite(str(folder / "frame_002.png"), good)

    loader = ImageLoader(str(folder))
    frames = loader.frames()
    assert next(frames) is not None
    with pytest.raises(OSError, match="frame_001"):
        next(frames)


def test_read_only_destination_cleanup_allows_later_exports(tmp_path: Path):
    """Replacing a read-only result cleans work files and permits another export."""

    target = tmp_path / "results.csv"

    def write_generation_one(staged: Path) -> None:
        staged.write_bytes(b"gen1")

    atomic_write_file_set([(target, write_generation_one)])
    os.chmod(target, stat.S_IREAD)

    def write_generation_two(staged: Path) -> None:
        staged.write_bytes(b"gen2")

    atomic_write_file_set([(target, write_generation_two)])

    assert target.read_bytes() == b"gen2"
    assert not list(tmp_path.glob(".shinari-export-*"))

    unrelated = tmp_path / "other.csv"

    def write_unrelated(staged: Path) -> None:
        staged.write_bytes(b"other")

    atomic_write_file_set([(unrelated, write_unrelated)])
    assert unrelated.read_bytes() == b"other"
    assert not list(tmp_path.glob(".shinari-export-*"))


def test_committed_journal_cleanup_retry_allows_next_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A simulated cleanup failure retains the completed export's journal.

    Restoring cleanup lets the next export remove that journal and finish.
    """

    import src.core.io_handler as io_handler_module

    target = tmp_path / "results.csv"

    def write_generation_one(staged: Path) -> None:
        staged.write_bytes(b"gen1")

    # Leave the completed export's journal by simulating a cleanup error.
    real_cleanup = io_handler_module._cleanup_export_journal_work

    def failing_cleanup(entries):
        return ["simulated: work file is held open by another process"]

    monkeypatch.setattr(
        io_handler_module, "_cleanup_export_journal_work", failing_cleanup
    )
    atomic_write_file_set([(target, write_generation_one)])
    monkeypatch.setattr(
        io_handler_module, "_cleanup_export_journal_work", real_cleanup
    )
    assert list(tmp_path.glob(".shinari-export-journal-*.json"))

    # Retry journal cleanup with the original function restored.
    def write_generation_two(staged: Path) -> None:
        staged.write_bytes(b"gen2")

    atomic_write_file_set([(target, write_generation_two)])
    assert target.read_bytes() == b"gen2"
    assert not list(tmp_path.glob(".shinari-export-*"))
