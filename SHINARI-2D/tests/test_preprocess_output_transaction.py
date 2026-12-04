"""Tests for grouped preprocessing output replacement and interrupted-process recovery."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from src.preprocess import output_transaction as transaction_module
from src.preprocess.output_transaction import (
    OutputTransaction,
    OutputTransactionError,
    OutputTransactionGroup,
    recover_output_transactions,
)


def _transaction_workspaces(parent: Path) -> list[Path]:
    return sorted(parent.glob(".shinari-output-transaction-*"))


def test_commit_replaces_file_and_directory_as_one_set(tmp_path: Path) -> None:
    stack = tmp_path / "result.tif"
    video = tmp_path / "result.avi"
    folder = tmp_path / "result_frames"
    stack.write_bytes(b"old-stack")
    video.write_bytes(b"old-video")
    folder.mkdir()
    (folder / "old.tif").write_bytes(b"old-frame")

    with OutputTransaction([stack, video, folder]) as transaction:
        transaction.staged_path(stack).write_bytes(b"new-stack")
        transaction.staged_path(video).write_bytes(b"new-video")
        staged_folder = transaction.staged_path(folder)
        staged_folder.mkdir()
        (staged_folder / "new.tif").write_bytes(b"new-frame")
        transaction.commit()

    assert stack.read_bytes() == b"new-stack"
    assert video.read_bytes() == b"new-video"
    assert not (folder / "old.tif").exists()
    assert (folder / "new.tif").read_bytes() == b"new-frame"
    assert _transaction_workspaces(tmp_path) == []


def test_transaction_rejects_outputs_in_different_parents(tmp_path: Path) -> None:
    first_parent = tmp_path / "first"
    second_parent = tmp_path / "second"
    first_parent.mkdir()
    second_parent.mkdir()

    with pytest.raises(OutputTransactionError, match="same parent"):
        OutputTransaction([first_parent / "a.tif", second_parent / "b.avi"])

    assert _transaction_workspaces(first_parent) == []
    assert _transaction_workspaces(second_parent) == []


def test_pending_publication_rolls_back_at_unfinalized_context_exit(tmp_path):
    final = tmp_path / "output.tif"
    final.write_bytes(b"old")
    with OutputTransaction([final]) as transaction:
        transaction.staged_path(final).write_bytes(b"new")
        transaction.publish_pending()
        assert final.read_bytes() == b"new"
        assert _transaction_workspaces(tmp_path)
    assert final.read_bytes() == b"old"
    assert _transaction_workspaces(tmp_path) == []
    with OutputTransaction([final]) as following:
        following.staged_path(final).write_bytes(b"next")
        following.commit()
    assert final.read_bytes() == b"next"


def test_finalized_pending_publication_is_kept_on_context_exit(tmp_path):
    final = tmp_path / "output.tif"
    final.write_bytes(b"old")
    with OutputTransaction([final]) as transaction:
        transaction.staged_path(final).write_bytes(b"new")
        transaction.publish_pending()
        transaction.publish_pending()
        transaction.finalize()
        transaction.commit()
    assert final.read_bytes() == b"new"
    assert _transaction_workspaces(tmp_path) == []


def test_commit_succeeds_in_longer_output_parent(tmp_path):
    # Exercise journal creation within a longer output parent path.
    extra = max(1, 156 - len(str(tmp_path)))
    parent = tmp_path / ("p" * extra)
    parent.mkdir()
    final = parent / "result.tif"
    with OutputTransaction([final]) as transaction:
        transaction.staged_path(final).write_bytes(b"complete")
        transaction.commit()
    assert final.read_bytes() == b"complete"


def test_keyboard_interrupt_aborts_staging_and_preserves_old_outputs(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.tif"
    second = tmp_path / "second.avi"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")

    with pytest.raises(KeyboardInterrupt):
        with OutputTransaction([first, second]) as transaction:
            transaction.staged_path(first).write_bytes(b"new-first")
            transaction.staged_path(second).write_bytes(b"new-second")
            raise KeyboardInterrupt

    assert first.read_bytes() == b"old-first"
    assert second.read_bytes() == b"old-second"
    assert _transaction_workspaces(tmp_path) == []


def test_active_transaction_is_not_recovered_by_another_caller(tmp_path: Path) -> None:
    final = tmp_path / "result.tif"
    with OutputTransaction([final]) as transaction:
        transaction.staged_path(final).write_bytes(b"still-writing")
        results = recover_output_transactions(tmp_path)
        assert [result.action for result in results] == ["skipped_active"]
        assert not final.exists()

    assert _transaction_workspaces(tmp_path) == []


def test_next_run_discards_output_from_process_killed_while_writing(
    tmp_path: Path,
) -> None:
    final = tmp_path / "result.tif"
    final.write_bytes(b"old")
    script = textwrap.dedent(
        """
        import os
        import sys
        from pathlib import Path
        from src.preprocess.output_transaction import OutputTransaction

        parent = Path(sys.argv[1])
        final = parent / "result.tif"
        transaction = OutputTransaction([final])
        transaction.staged_path(final).write_bytes(b"partial")
        os._exit(71)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    assert completed.returncode == 71
    assert _transaction_workspaces(tmp_path)

    results = recover_output_transactions(tmp_path)

    assert [result.action for result in results] == ["discarded_unstarted"]
    assert final.read_bytes() == b"old"
    assert _transaction_workspaces(tmp_path) == []


def test_next_run_rolls_back_process_killed_after_first_promotion(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.tif"
    second = tmp_path / "second.avi"
    folder = tmp_path / "frames"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")
    folder.mkdir()
    (folder / "old.tif").write_bytes(b"old-frame")

    script = textwrap.dedent(
        """
        import os
        import sys
        from pathlib import Path
        import src.preprocess.output_transaction as module
        from src.preprocess.output_transaction import OutputTransaction

        parent = Path(sys.argv[1])
        first = parent / "first.tif"
        second = parent / "second.avi"
        folder = parent / "frames"
        transaction = OutputTransaction([first, second, folder])
        transaction.staged_path(first).write_bytes(b"new-first")
        transaction.staged_path(second).write_bytes(b"new-second")
        staged_folder = transaction.staged_path(folder)
        staged_folder.mkdir()
        (staged_folder / "new.tif").write_bytes(b"new-frame")

        real_promote = module._rename_without_overwrite
        def promote_then_kill(source, destination):
            real_promote(source, destination)
            os._exit(72)
        module._rename_without_overwrite = promote_then_kill
        transaction.commit()
        """
    )
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    assert completed.returncode == 72

    results = recover_output_transactions(tmp_path)

    assert [result.action for result in results] == ["rolled_back"]
    assert first.read_bytes() == b"old-first"
    assert second.read_bytes() == b"old-second"
    assert (folder / "old.tif").read_bytes() == b"old-frame"
    assert not (folder / "new.tif").exists()
    assert _transaction_workspaces(tmp_path) == []


def test_next_run_keeps_complete_set_when_killed_after_commit_record(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.tif"
    second = tmp_path / "second.avi"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")
    script = textwrap.dedent(
        """
        import os
        import sys
        from pathlib import Path
        import src.preprocess.output_transaction as module
        from src.preprocess.output_transaction import OutputTransaction

        parent = Path(sys.argv[1])
        first = parent / "first.tif"
        second = parent / "second.avi"
        transaction = OutputTransaction([first, second])
        transaction.staged_path(first).write_bytes(b"new-first")
        transaction.staged_path(second).write_bytes(b"new-second")
        module._cleanup_workspace = lambda _workspace: os._exit(73)
        transaction.commit()
        """
    )
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    assert completed.returncode == 73

    results = recover_output_transactions(tmp_path)

    assert [result.action for result in results] == ["cleaned_committed"]
    assert first.read_bytes() == b"new-first"
    assert second.read_bytes() == b"new-second"
    assert _transaction_workspaces(tmp_path) == []


def test_read_only_original_is_cleaned_before_following_publication(
    tmp_path: Path,
) -> None:
    """Clean a read-only backup before publishing another output.

    The original retains its read-only attribute in the backup folder.
    Verify that cleanup removes the workspace and a following publication
    succeeds in the same parent folder.
    """

    final = tmp_path / "result.tif"
    final.write_bytes(b"gen1")
    os.chmod(final, stat.S_IREAD)

    with OutputTransaction([final]) as transaction:
        transaction.staged_path(final).write_bytes(b"gen2")
        transaction.commit()

    assert final.read_bytes() == b"gen2"
    assert _transaction_workspaces(tmp_path) == []

    unrelated = tmp_path / "other.tif"
    with OutputTransaction([unrelated]) as transaction:
        transaction.staged_path(unrelated).write_bytes(b"other")
        transaction.commit()
    assert unrelated.read_bytes() == b"other"
    assert _transaction_workspaces(tmp_path) == []


def test_user_deleted_output_after_commit_record_does_not_lock_folder(
    tmp_path: Path,
) -> None:
    """Clean committed backups after one published output is deleted.

    Recovery leaves the remaining published output in place, removes the
    transaction workspace, and allows a following publication.
    """

    first = tmp_path / "first.tif"
    second = tmp_path / "second.avi"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")
    script = textwrap.dedent(
        """
        import os
        import sys
        from pathlib import Path
        import src.preprocess.output_transaction as module
        from src.preprocess.output_transaction import OutputTransaction

        parent = Path(sys.argv[1])
        first = parent / "first.tif"
        second = parent / "second.avi"
        transaction = OutputTransaction([first, second])
        transaction.staged_path(first).write_bytes(b"new-first")
        transaction.staged_path(second).write_bytes(b"new-second")
        module._cleanup_workspace = lambda _workspace: os._exit(74)
        transaction.commit()
        """
    )
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    assert completed.returncode == 74

    second.unlink()

    results = recover_output_transactions(tmp_path)

    assert [result.action for result in results] == ["cleaned_committed"]
    assert first.read_bytes() == b"new-first"
    assert not second.exists()
    assert _transaction_workspaces(tmp_path) == []

    unrelated = tmp_path / "other.tif"
    with OutputTransaction([unrelated]) as transaction:
        transaction.staged_path(unrelated).write_bytes(b"other")
        transaction.commit()
    assert unrelated.read_bytes() == b"other"


@pytest.mark.parametrize("temp_name", [
    ".transaction.json." + "b" * 32 + ".tmp", ".j-12345678.tmp",
])
def test_orphan_with_journal_temp_file_is_discarded(tmp_path: Path, temp_name: str) -> None:
    """Discard an orphan workspace containing a recognized journal temporary file.

    The supported temporary names are transaction artifacts rather than
    unexpected files when no completed journal exists.
    """

    workspace = tmp_path / (".shinari-output-transaction-" + "a" * 32)
    workspace.mkdir()
    (workspace / "new").mkdir()
    (workspace / "backup").mkdir()
    (workspace / temp_name).write_bytes(b"{")

    results = recover_output_transactions(tmp_path)

    assert [result.action for result in results] == ["discarded_unstarted"]
    assert _transaction_workspaces(tmp_path) == []


def test_foreign_file_at_final_path_preserves_both_and_restores_others(
    tmp_path: Path,
) -> None:
    """A promotion conflict must not strand the other originals.

    Recovery restores every non-conflicted entry, leaves the foreign file in
    place, publishes the stranded backup under a visible ``.recovered`` name,
    and releases the folder for later publications.
    """

    first = tmp_path / "first.tif"
    second = tmp_path / "second.avi"
    folder = tmp_path / "frames"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")
    folder.mkdir()
    (folder / "old.tif").write_bytes(b"old-frame")

    script = textwrap.dedent(
        """
        import os
        import sys
        from pathlib import Path
        import src.preprocess.output_transaction as module
        from src.preprocess.output_transaction import OutputTransaction

        parent = Path(sys.argv[1])
        first = parent / "first.tif"
        second = parent / "second.avi"
        folder = parent / "frames"
        transaction = OutputTransaction([first, second, folder])
        transaction.staged_path(first).write_bytes(b"new-first")
        transaction.staged_path(second).write_bytes(b"new-second")
        staged_folder = transaction.staged_path(folder)
        staged_folder.mkdir()
        (staged_folder / "new.tif").write_bytes(b"new-frame")

        real_promote = module._rename_without_overwrite
        def promote_then_kill(source, destination):
            real_promote(source, destination)
            os._exit(75)
        module._rename_without_overwrite = promote_then_kill
        transaction.commit()
        """
    )
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    assert completed.returncode == 75

    # An external process (a sync client restoring "missing" files, another
    # tool writing the same name) recreates one backed-up output.
    second.write_bytes(b"foreign")

    results = recover_output_transactions(tmp_path)

    assert [result.action for result in results] == ["rolled_back"]
    assert first.read_bytes() == b"old-first"
    assert (folder / "old.tif").read_bytes() == b"old-frame"
    assert not (folder / "new.tif").exists()
    assert second.read_bytes() == b"foreign"
    recovered = sorted(tmp_path.glob("second.avi.recovered*"))
    assert [path.read_bytes() for path in recovered] == [b"old-second"]
    assert _transaction_workspaces(tmp_path) == []

    unrelated = tmp_path / "other.tif"
    with OutputTransaction([unrelated]) as transaction:
        transaction.staged_path(unrelated).write_bytes(b"other")
        transaction.commit()
    assert unrelated.read_bytes() == b"other"


def test_recovery_scan_keeps_a_workspace_that_is_being_finalized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recovery scan must not fail on a publication that another writer finalizes.

    The scan lists the output folder and then inspects each workspace. Start
    the other transaction's ``finalize`` between those two steps. Its workspace
    must stay in place until the scan releases the parent lock; otherwise the
    scan reports that the path disappeared and the new transaction fails.
    """

    first = tmp_path / "first.tif"
    second = tmp_path / "second.tif"
    publisher = OutputTransaction([first])
    publisher.staged_path(first).write_bytes(b"first")
    publisher.publish_pending()

    # Set once ``finalize`` has returned or has started waiting for the parent lock.
    settled = threading.Event()
    errors: list[BaseException] = []

    def finalize() -> None:
        try:
            publisher.finalize()
        except BaseException as exc:
            errors.append(exc)
        finally:
            settled.set()

    finalizer = threading.Thread(target=finalize)
    real_acquire = transaction_module._FileLock.acquire
    real_identity = transaction_module._identity
    started = False

    def acquire(lock, *, blocking: bool, timeout: float = 30.0) -> bool:
        if (
            threading.current_thread() is finalizer
            and lock.path.name == transaction_module._PARENT_LOCK_NAME
        ):
            settled.set()
        return real_acquire(lock, blocking=blocking, timeout=timeout)

    def identity(path: Path):
        nonlocal started
        if not started and path == publisher.workspace:
            # The scan listed the publisher's workspace and now inspects it.
            started = True
            finalizer.start()
            assert settled.wait(timeout=30)
        return real_identity(path)

    monkeypatch.setattr(transaction_module._FileLock, "acquire", acquire)
    monkeypatch.setattr(transaction_module, "_identity", identity)

    try:
        with OutputTransaction([second]) as following:
            following.staged_path(second).write_bytes(b"second")
            following.commit()
    finally:
        if started:
            finalizer.join(timeout=30)

    assert started
    assert not finalizer.is_alive()
    assert errors == []
    assert first.read_bytes() == b"first"
    assert second.read_bytes() == b"second"
    assert _transaction_workspaces(tmp_path) == []


def test_finalize_defers_cleanup_while_parent_lock_is_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A busy parent lock must not turn a completed publication into a failure.

    ``finalize`` leaves the workspace with its committed journal when it cannot
    take the parent lock in time. The retained original is already deleted,
    and a later recovery removes the workspace and keeps the new output.
    """

    final = tmp_path / "result.tif"
    final.write_bytes(b"old")
    transaction = OutputTransaction([final])
    transaction.staged_path(final).write_bytes(b"new")
    transaction.publish_pending()

    real_acquire = transaction_module._FileLock.acquire

    def acquire_briefly(lock, *, blocking: bool, timeout: float = 30.0) -> bool:
        del timeout
        return real_acquire(lock, blocking=blocking, timeout=0.2)

    with transaction_module._parent_guard(transaction.parent):
        with monkeypatch.context() as patch:
            patch.setattr(transaction_module._FileLock, "acquire", acquire_briefly)
            transaction.finalize()

        assert transaction.is_committed
        assert final.read_bytes() == b"new"
        [workspace] = _transaction_workspaces(tmp_path)
        assert (workspace / "transaction.json").is_file()
        assert not (workspace / "backup").exists()

    results = recover_output_transactions(tmp_path)

    assert [result.action for result in results] == ["cleaned_committed"]
    assert final.read_bytes() == b"new"
    assert _transaction_workspaces(tmp_path) == []


def test_finalize_removes_workspace_whose_backup_entry_is_not_a_directory(
    tmp_path: Path,
) -> None:
    """An unexpected backup entry is removed with the rest of the workspace."""

    final = tmp_path / "result.tif"
    transaction = OutputTransaction([final])
    transaction.staged_path(final).write_bytes(b"new")
    transaction.publish_pending()
    backup = transaction.workspace / "backup"
    backup.rmdir()
    backup.write_bytes(b"not a directory")

    transaction.finalize()

    assert final.read_bytes() == b"new"
    assert _transaction_workspaces(tmp_path) == []


def test_finalize_removes_workspace_while_holding_parent_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The workspace must be removed under the parent lock, not after its release.

    A recovery scan lists the workspaces while it holds the parent lock. A
    ``finalize`` that released that lock before removing its workspace would
    let the workspace vanish in the middle of such a scan.
    """

    final = tmp_path / "result.tif"
    transaction = OutputTransaction([final])
    transaction.staged_path(final).write_bytes(b"new")
    transaction.publish_pending()

    real_cleanup = transaction_module._cleanup_workspace
    parent_lock_was_held: list[bool] = []

    def cleanup(workspace: Path) -> None:
        # A second handle cannot take the parent lock while finalize holds it.
        probe = transaction_module._FileLock(
            transaction.parent / transaction_module._PARENT_LOCK_NAME
        )
        taken = probe.acquire(blocking=False)
        if taken:
            probe.release()
        parent_lock_was_held.append(not taken)
        real_cleanup(workspace)

    monkeypatch.setattr(transaction_module, "_cleanup_workspace", cleanup)
    transaction.finalize()

    assert parent_lock_was_held == [True]
    assert final.read_bytes() == b"new"
    assert _transaction_workspaces(tmp_path) == []


def test_finalize_keeps_transaction_lock_while_deleting_retained_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovery by another caller must skip the workspace while its backup is deleted.

    ``finalize`` deletes the retained original before it takes the parent
    lock. Its transaction lock is what keeps a recovery scan that runs at that
    moment from cleaning the same workspace.
    """

    final = tmp_path / "result.tif"
    final.write_bytes(b"old")
    transaction = OutputTransaction([final])
    transaction.staged_path(final).write_bytes(b"new")
    transaction.publish_pending()

    real_remove = transaction_module._force_remove_tree
    scans: list[list[str]] = []

    def remove(path: Path) -> None:
        if Path(path).name == "backup":
            scans.append(
                [result.action for result in recover_output_transactions(tmp_path)]
            )
        real_remove(path)

    monkeypatch.setattr(transaction_module, "_force_remove_tree", remove)
    transaction.finalize()

    assert scans == [["skipped_active"]]
    assert final.read_bytes() == b"new"
    assert _transaction_workspaces(tmp_path) == []


def _lock_first_byte_of_new_lock_file(path: Path) -> int:
    """Create an empty lock file and lock its first byte through a separate handle.

    Writers that start together in a new output folder can both see the lock
    file empty. This is the state the slower one meets after the faster one
    has taken the lock.
    """

    import msvcrt

    holder = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        msvcrt.locking(holder, msvcrt.LK_NBLCK, 1)
    except BaseException:
        os.close(holder)
        raise
    return holder


def _unlock_first_byte(holder: int) -> None:
    import msvcrt

    os.lseek(holder, 0, os.SEEK_SET)
    msvcrt.locking(holder, msvcrt.LK_UNLCK, 1)


@pytest.mark.skipif(os.name != "nt", reason="Windows byte-range lock on the lock file")
def test_lock_file_first_write_that_meets_another_writers_lock_reports_busy(
    tmp_path: Path,
) -> None:
    """A writer that saw the lock file empty must reach the lock wait, not fail."""

    path = tmp_path / transaction_module._PARENT_LOCK_NAME
    holder = _lock_first_byte_of_new_lock_file(path)
    lock = transaction_module._FileLock(path)
    try:
        assert os.fstat(holder).st_size == 0
        assert lock.acquire(blocking=False) is False
    finally:
        _unlock_first_byte(holder)
        os.close(holder)

    assert lock.acquire(blocking=True, timeout=2.0) is True
    lock.release()


@pytest.mark.skipif(os.name != "nt", reason="Windows byte-range lock on the lock file")
def test_transaction_start_waits_for_parent_lock_taken_on_new_lock_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first writers in a new output folder must not fail one another.

    Another writer holds the parent lock when this transaction starts and
    releases it while this transaction waits. The transaction then completes.
    """

    final = tmp_path / "result.tif"
    holder = _lock_first_byte_of_new_lock_file(
        tmp_path / transaction_module._PARENT_LOCK_NAME
    )
    real_lock_once = transaction_module._FileLock._lock_once
    busy = 0

    def lock_once(lock) -> None:
        nonlocal busy
        try:
            real_lock_once(lock)
        except OSError:
            # The other writer releases the lock once this one has found it busy.
            busy += 1
            if busy == 1:
                _unlock_first_byte(holder)
            raise

    monkeypatch.setattr(transaction_module._FileLock, "_lock_once", lock_once)
    try:
        with OutputTransaction([final]) as transaction:
            transaction.staged_path(final).write_bytes(b"new")
            transaction.commit()
    finally:
        if busy == 0:
            _unlock_first_byte(holder)
        os.close(holder)

    assert busy == 1
    assert final.read_bytes() == b"new"
    assert _transaction_workspaces(tmp_path) == []


def _extended_length_form(path: Path) -> Path:
    r"""Return the ``\\?\`` spelling of an absolute Windows path."""

    text = str(path)
    if text.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + text[2:])
    return Path("\\\\?\\" + text)


@pytest.mark.skipif(os.name != "nt", reason="Windows extended-length path prefix")
@pytest.mark.parametrize("killed_writer_has_prefix", [True, False])
def test_workspace_left_under_the_other_spelling_of_the_folder_is_recovered(
    tmp_path: Path, killed_writer_has_prefix: bool
) -> None:
    r"""The ``\\?\`` and the plain spelling of a folder name the same parent.

    ``Path.resolve()`` can return the ``\\?\`` spelling of a new output folder
    to one of several writers that start together, and that writer records it
    in its journal. When a writer is killed after publication, the next writer
    may see the other spelling. It must clean up the leftover workspace and
    publish, not reject the journal as naming a different parent.
    """

    plain = tmp_path.resolve()
    prefixed = _extended_length_form(plain)
    killed_parent, next_parent = (
        (prefixed, plain) if killed_writer_has_prefix else (plain, prefixed)
    )
    script = textwrap.dedent(
        """
        import os
        import sys
        from pathlib import Path
        from src.preprocess.output_transaction import OutputTransaction

        final = Path(sys.argv[1]) / "first.tif"
        transaction = OutputTransaction([final])
        transaction.staged_path(final).write_bytes(b"first")
        transaction.publish_pending()
        os._exit(76)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script, str(killed_parent)],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    assert completed.returncode == 76
    [workspace] = _transaction_workspaces(plain)
    journal = json.loads((workspace / "transaction.json").read_text(encoding="utf-8"))
    assert Path(journal["parent"]) == killed_parent

    second = next_parent / "second.tif"
    with OutputTransaction([second]) as transaction:
        assert transaction.parent == next_parent
        transaction.staged_path(second).write_bytes(b"second")
        transaction.commit()

    assert (plain / "first.tif").read_bytes() == b"first"
    assert (plain / "second.tif").read_bytes() == b"second"
    assert _transaction_workspaces(plain) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows extended-length path prefix")
def test_outputs_resolved_to_both_spellings_of_one_folder_stay_one_set(
    tmp_path: Path,
) -> None:
    r"""One writer can get both spellings of its folder for outputs of one set.

    The outputs then still belong to one transaction, so they are replaced
    together.
    """

    plain = tmp_path.resolve()
    stack = _extended_length_form(plain) / "result.tif"
    video = plain / "result.avi"

    with OutputTransactionGroup([stack, video]) as transaction:
        transaction.staged_path(stack).write_bytes(b"stack")
        transaction.staged_path(video).write_bytes(b"video")
        assert len(_transaction_workspaces(plain)) == 1
        transaction.commit()

    assert (plain / "result.tif").read_bytes() == b"stack"
    assert (plain / "result.avi").read_bytes() == b"video"
    assert _transaction_workspaces(plain) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows extended-length path prefix")
def test_extended_length_spelling_of_another_folder_is_a_different_parent(
    tmp_path: Path,
) -> None:
    r"""Ignoring the ``\\?\`` prefix must not merge different folders."""

    first_parent = tmp_path / "first"
    second_parent = tmp_path / "second"
    first_parent.mkdir()
    second_parent.mkdir()

    with pytest.raises(OutputTransactionError, match="same parent"):
        OutputTransaction(
            [
                _extended_length_form(first_parent.resolve()) / "a.tif",
                second_parent / "b.avi",
            ]
        )

    assert _transaction_workspaces(first_parent) == []
    assert _transaction_workspaces(second_parent) == []
