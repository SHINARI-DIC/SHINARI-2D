"""Output transactions on volumes whose file IDs change when an entry moves.

On FAT-type volumes Windows can derive a file ID from where the directory
entry is stored, so publishing ``<parent>/.shinari-output-transaction-<id>/
new/<name>`` into ``<parent>`` can give the same file a new ID.  Comparing IDs
there reported finished exports as failed.  The transaction now asks for the
file-system name and uses IDs only on NTFS and ReFS.

Emulation used here (no other drive is touched):

* ``os.lstat`` and ``os.stat`` are replaced so that entries strictly below one
  test folder, the "external drive", get another ``st_ino``.  ``location``
  derives it from the containing folder and the name (a move changes it);
  ``volatile`` returns a different number on every call.  Every other stat
  value is the real one.
* ``output_transaction._filesystem_name`` answers ``"exFAT"`` for that folder.
* :func:`install_emulation` installs both without monkeypatch for the child
  processes that stop in the middle of a transaction.

Limits of this emulation:

1. The files live on the test machine's volume (NTFS on Windows), so times
   have 100 ns steps and do not change on a rename.  Rounding by FAT or exFAT
   and the times read after reconnecting a drive are not reproduced; the
   tolerance is checked by shifting times with ``os.utime``.
2. Real FAT IDs follow the entry position, not the name.  The new rule does
   not read IDs on such volumes; both ID kinds passing shows that the way the
   IDs are made does not matter.
3. The file-system name is replaced, so what ``GetVolumeInformationW``
   answers on a real exFAT volume is not checked.  Every name other than NTFS
   and ReFS takes the same path.
4. Parallel batch runs use child processes the emulation does not reach;
   they run the same ``_run_one_task`` as serial runs.
5. Refused renames, files held open by other programs, the FAT32 4 GiB
   limit, and the time taken are not reproduced.
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
import json
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.preprocess.output_transaction as tx
from src.preprocess.output_transaction import (
    OutputTransaction,
    OutputTransactionConflictError,
    OutputTransactionGroup,
    recover_output_transactions,
)


REPO = Path(__file__).resolve().parents[1]
MODES = ("location", "volatile")
CHILD_TIMEOUT_SEC = 120
_REAL_LSTAT = os.lstat
_REAL_STAT = os.stat
_REAL_FILESYSTEM_NAME = tx._filesystem_name
_SEQUENCE_NAMES = (
    "st_mode", "st_ino", "st_dev", "st_nlink", "st_uid", "st_gid", "st_size",
)
_TX_LOGGER = "src.preprocess.output_transaction"

WINDOWS_ONLY = pytest.mark.skipif(os.name != "nt", reason="Windows volume API")


# ------------------------------------------------------------------ emulation


def _key(path) -> str:
    text = os.path.abspath(os.fspath(path))
    if text[:8].upper() == "\\\\?\\UNC\\":
        text = "\\\\" + text[8:]
    elif text.startswith("\\\\?\\"):
        text = text[4:]
    return os.path.normcase(text)


def _with_ino(st: os.stat_result, ino: int) -> os.stat_result:
    sequence = list(st[: st.n_sequence_fields])
    sequence[1] = ino
    extra = {
        name: getattr(st, name)
        for name in dir(st)
        if name.startswith("st_") and name not in _SEQUENCE_NAMES
    }
    return os.stat_result(sequence, extra)


class FatIdEmulation:
    """Replace file IDs below ``root`` and name its volume exFAT."""

    def __init__(self, root: Path, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(mode)
        self.root = _key(root)
        self.mode = mode
        self.calls = 0
        self._counter = itertools.count(1)

    def _below(self, path, *, include_root: bool) -> bool:
        if isinstance(path, int):
            return False
        try:
            text = os.fspath(path)
        except TypeError:
            return False
        if isinstance(text, bytes):
            return False
        key = _key(text)
        return key.startswith(self.root + os.sep) or (
            include_root and key == self.root
        )

    def ino(self, path) -> int:
        if self.mode == "volatile":
            return (next(self._counter) * 2_654_435_761 + 97) & ((1 << 63) - 1) or 1
        parent, name = os.path.split(_key(path))
        digest = hashlib.sha256(f"{parent}\0{name}".encode("utf-8")).digest()
        return (int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)) or 1

    def lstat(self, path, *, dir_fd=None):
        st = _REAL_LSTAT(path, dir_fd=dir_fd)
        if dir_fd is None and self._below(path, include_root=False):
            self.calls += 1
            return _with_ino(st, self.ino(path))
        return st

    def stat(self, path, *, dir_fd=None, follow_symlinks=True):
        st = _REAL_STAT(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
        if dir_fd is None and self._below(path, include_root=False):
            self.calls += 1
            return _with_ino(st, self.ino(path))
        return st

    def filesystem_name(self, directory) -> str | None:
        if self._below(directory, include_root=True):
            return "exFAT"
        return _REAL_FILESYSTEM_NAME(directory)


def install_emulation(root: Path, mode: str, monkeypatch=None) -> FatIdEmulation:
    """Install the emulation; without ``monkeypatch`` it stays for the process."""

    emulation = FatIdEmulation(Path(root), mode)
    if monkeypatch is None:
        os.lstat = emulation.lstat
        os.stat = emulation.stat
        tx._filesystem_name = emulation.filesystem_name
    else:
        monkeypatch.setattr(os, "lstat", emulation.lstat)
        monkeypatch.setattr(os, "stat", emulation.stat)
        monkeypatch.setattr(tx, "_filesystem_name", emulation.filesystem_name)
    return emulation


def require_stable_ids(path: Path) -> None:
    """Skip a control case when the test volume itself has no stable file IDs.

    Without this, a control on such a volume would also compare size and time
    and pass, so no case would check the NTFS path.
    """

    if not tx._file_ids_are_stable(path):
        pytest.skip("the control needs a volume with stable file IDs (NTFS, ReFS)")


def _make_env(tmp_path: Path, monkeypatch, mode: str) -> SimpleNamespace:
    drive = tmp_path / "drive"
    drive.mkdir()
    emulation = None
    if mode != "none":
        emulation = install_emulation(drive, mode, monkeypatch)
    else:
        require_stable_ids(drive)
    out = drive / "out"
    out.mkdir()
    return SimpleNamespace(drive=drive, out=out, mode=mode, emulation=emulation)


@pytest.fixture(params=MODES)
def fat(request, tmp_path, monkeypatch):
    return _make_env(tmp_path, monkeypatch, request.param)


@pytest.fixture(params=MODES + ("none",))
def fat_or_plain(request, tmp_path, monkeypatch):
    return _make_env(tmp_path, monkeypatch, request.param)


# -------------------------------------------------------------------- helpers


def _workspaces(parent: Path) -> list[Path]:
    return sorted(parent.glob(".shinari-output-transaction-*"))


def _recovered(parent: Path) -> list[str]:
    return sorted(path.name for path in parent.glob("*.recovered*"))


def _warnings(caplog) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _TX_LOGGER and record.levelno >= logging.WARNING
    ]


def _shift_mtime(path: Path, seconds: float) -> None:
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + int(seconds * 1e9)))


def _three_originals(parent: Path) -> tuple[Path, Path, Path]:
    first = parent / "first.tif"
    second = parent / "second.avi"
    folder = parent / "frames"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")
    folder.mkdir()
    (folder / "old.tif").write_bytes(b"old-frame")
    return first, second, folder


def _assert_three_restored(first: Path, second: Path, folder: Path) -> None:
    assert first.read_bytes() == b"old-first"
    assert second.read_bytes() == b"old-second"
    assert (folder / "old.tif").read_bytes() == b"old-frame"
    assert not (folder / "new.tif").exists()


_CHILD_PRELUDE = """
import os
import sys
from pathlib import Path
from tests.test_preprocess_output_transaction_fat_ids import install_emulation
import src.preprocess.output_transaction as module
from src.preprocess.output_transaction import OutputTransaction

parent = Path(sys.argv[1])
if sys.argv[3] != "none":
    install_emulation(Path(sys.argv[2]), sys.argv[3])
"""

_KILL_AFTER_FIRST_PROMOTION = """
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
    os._exit(81)
module._rename_without_overwrite = promote_then_kill
transaction.commit()
"""


def _run_child(body: str, env: SimpleNamespace, expected_code: int) -> None:
    """Run a transaction in a child process that ends with ``os._exit``."""

    script = textwrap.dedent(_CHILD_PRELUDE) + textwrap.dedent(body)
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script, str(env.out), str(env.drive), env.mode],
        cwd=REPO,
        check=False,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=CHILD_TIMEOUT_SEC,
    )
    assert completed.returncode == expected_code, completed.stderr[-3000:]


def _replace_after_rename(monkeypatch, target: str, make_replacement) -> None:
    """Let another process replace ``target`` right after it is published."""

    real = tx._rename_without_overwrite

    def wrapper(source, destination):
        real(source, destination)
        if Path(destination).name == target:
            make_replacement(Path(destination))

    monkeypatch.setattr(tx, "_rename_without_overwrite", wrapper)


# ---------------------------------------------------------------- volume name


@WINDOWS_ONLY
def test_filesystem_name_reads_the_volume_of_plain_and_extended_paths(tmp_path):
    name = tx._filesystem_name(tmp_path)
    assert isinstance(name, str) and name
    extended = Path("\\\\?\\" + os.path.abspath(tmp_path))
    assert tx._filesystem_name(extended) == name
    assert tx._filesystem_name(tmp_path / "missing" / "child") == name


class _FakeFunction:
    def __init__(self, result=0, error: BaseException | None = None) -> None:
        self.result = result
        self.error = error
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        if self.error is not None:
            raise self.error
        return self.result


class _FakeKernel:
    def __init__(self, path_function, information_function) -> None:
        self.GetVolumePathNameW = path_function
        self.GetVolumeInformationW = information_function


@WINDOWS_ONLY
@pytest.mark.parametrize(
    "kernel",
    [
        pytest.param(lambda: _FakeKernel(_FakeFunction(0), _FakeFunction(1)),
                     id="volume-path-fails"),
        pytest.param(lambda: _FakeKernel(_FakeFunction(1), _FakeFunction(0)),
                     id="volume-information-fails"),
        pytest.param(lambda: _FakeKernel(_FakeFunction(1), _FakeFunction(1)),
                     id="empty-name"),
        pytest.param(lambda: _FakeKernel(_FakeFunction(error=OSError("x")),
                                         _FakeFunction(1)),
                     id="call-raises"),
    ],
)
def test_filesystem_name_is_none_when_the_volume_api_fails(tmp_path, monkeypatch, kernel):
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: kernel())
    assert tx._filesystem_name(tmp_path) is None


@WINDOWS_ONLY
def test_filesystem_name_is_none_when_kernel32_cannot_be_loaded(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("cannot load")

    monkeypatch.setattr(ctypes, "WinDLL", refuse)
    assert tx._filesystem_name(tmp_path) is None


@WINDOWS_ONLY
@pytest.mark.parametrize(
    ("name", "stable"),
    [
        ("NTFS", True), ("ntfs", True), ("ReFS", True),
        ("exFAT", False), ("FAT32", False), ("FAT", False), ("UDF", False),
        ("", False), (None, False),
    ],
)
def test_only_ntfs_and_refs_ids_are_trusted(tmp_path, monkeypatch, name, stable):
    monkeypatch.setattr(tx, "_filesystem_name", lambda _directory: name)
    assert tx._file_ids_are_stable(tmp_path) is stable


# ------------------------------------------------------------- normal commits


def test_new_file_and_folder_are_committed(fat, caplog):
    caplog.set_level(logging.INFO, logger=_TX_LOGGER)
    stack = fat.out / "result.tif"
    folder = fat.out / "frames"
    with OutputTransaction([stack, folder]) as transaction:
        assert transaction._stable_ids is False
        transaction.staged_path(stack).write_bytes(b"new-stack")
        staged_folder = transaction.staged_path(folder)
        staged_folder.mkdir()
        (staged_folder / "Img000000.tif").write_bytes(b"new-frame")
        transaction.commit()

    assert stack.read_bytes() == b"new-stack"
    assert (folder / "Img000000.tif").read_bytes() == b"new-frame"
    assert _recovered(fat.out) == []
    assert _workspaces(fat.out) == []
    assert _warnings(caplog) == []
    assert fat.emulation.calls > 0


def test_existing_file_and_folder_are_replaced(fat, caplog):
    caplog.set_level(logging.INFO, logger=_TX_LOGGER)
    stack = fat.out / "result.tif"
    folder = fat.out / "frames"
    stack.write_bytes(b"old-stack")
    folder.mkdir()
    (folder / "old.tif").write_bytes(b"old-frame")

    with OutputTransaction([stack, folder]) as transaction:
        transaction.staged_path(stack).write_bytes(b"new-stack")
        staged_folder = transaction.staged_path(folder)
        staged_folder.mkdir()
        (staged_folder / "new.tif").write_bytes(b"new-frame")
        transaction.commit()

    assert stack.read_bytes() == b"new-stack"
    assert sorted(path.name for path in folder.iterdir()) == ["new.tif"]
    assert _recovered(fat.out) == []
    assert _workspaces(fat.out) == []
    assert _warnings(caplog) == []


# ------------------------------------------------------------- rollback paths


def test_unfinalized_publication_restores_originals(fat):
    stack = fat.out / "result.tif"
    folder = fat.out / "frames"
    stack.write_bytes(b"old-stack")
    folder.mkdir()
    (folder / "old.tif").write_bytes(b"old-frame")

    with OutputTransaction([stack, folder]) as transaction:
        transaction.staged_path(stack).write_bytes(b"new-stack!")
        staged_folder = transaction.staged_path(folder)
        staged_folder.mkdir()
        (staged_folder / "new.tif").write_bytes(b"new-frame")
        transaction.publish_pending()
        assert stack.read_bytes() == b"new-stack!"

    assert stack.read_bytes() == b"old-stack"
    assert sorted(path.name for path in folder.iterdir()) == ["old.tif"]
    assert _recovered(fat.out) == []
    assert _workspaces(fat.out) == []


def test_failure_in_second_parent_restores_the_first(fat):
    first_parent = fat.out / "a"
    second_parent = fat.out / "b"
    first_parent.mkdir()
    second_parent.mkdir()
    first = first_parent / "result.tif"
    second = second_parent / "result.avi"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")

    with pytest.raises(tx.OutputTransactionError, match="staged output is missing"):
        with OutputTransactionGroup([first, second]) as group:
            group.staged_path(first).write_bytes(b"new-first")
            # The second staged output is never written, so its publication fails
            # after the first parent already published.
            group.commit()

    assert first.read_bytes() == b"old-first"
    assert second.read_bytes() == b"old-second"
    assert _recovered(first_parent) == [] and _recovered(second_parent) == []
    assert _workspaces(first_parent) == [] and _workspaces(second_parent) == []


# ---------------------------------------------------------- interrupted runs


def test_recovery_after_kill_in_promotion_restores_all_originals(fat, caplog):
    caplog.set_level(logging.INFO, logger=_TX_LOGGER)
    first, second, folder = _three_originals(fat.out)
    _run_child(_KILL_AFTER_FIRST_PROMOTION, fat, 81)
    assert first.read_bytes() == b"new-first"

    results = recover_output_transactions(fat.out)

    assert [result.action for result in results] == ["rolled_back"]
    _assert_three_restored(first, second, folder)
    assert _recovered(fat.out) == []
    assert _workspaces(fat.out) == []
    assert _warnings(caplog) == []


@pytest.mark.parametrize("seconds", [1.5, -1.5])
def test_recovery_accepts_times_within_the_fat_step(fat, seconds):
    first, second, folder = _three_originals(fat.out)
    _run_child(_KILL_AFTER_FIRST_PROMOTION, fat, 81)
    (workspace,) = _workspaces(fat.out)
    for name in ("0000-first.tif", "0001-second.avi", "0002-frames"):
        _shift_mtime(workspace / "backup" / name, seconds)
    _shift_mtime(first, seconds)

    results = recover_output_transactions(fat.out)

    assert [result.action for result in results] == ["rolled_back"]
    _assert_three_restored(first, second, folder)
    assert _recovered(fat.out) == []
    assert _workspaces(fat.out) == []


def test_recovery_keeps_entries_whose_time_moved_beyond_the_step(fat):
    first, second, folder = _three_originals(fat.out)
    _run_child(_KILL_AFTER_FIRST_PROMOTION, fat, 81)
    (workspace,) = _workspaces(fat.out)
    _shift_mtime(workspace / "backup" / "0000-first.tif", 5)
    _shift_mtime(first, 5)

    results = recover_output_transactions(fat.out)

    assert [result.action for result in results] == ["rolled_back"]
    # The published output stays and the previous one is kept beside it.
    assert first.read_bytes() == b"new-first"
    assert (fat.out / "first.tif.recovered").read_bytes() == b"old-first"
    assert second.read_bytes() == b"old-second"
    assert (folder / "old.tif").read_bytes() == b"old-frame"
    assert _recovered(fat.out) == ["first.tif.recovered"]
    assert _workspaces(fat.out) == []


def test_recovery_after_commit_record_keeps_new_outputs(fat, caplog):
    caplog.set_level(logging.INFO, logger=_TX_LOGGER)
    first = fat.out / "first.tif"
    second = fat.out / "second.avi"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")
    _run_child(
        """
        first = parent / "first.tif"
        second = parent / "second.avi"
        transaction = OutputTransaction([first, second])
        transaction.staged_path(first).write_bytes(b"new-first")
        transaction.staged_path(second).write_bytes(b"new-second")
        module._cleanup_workspace = lambda _workspace: os._exit(83)
        transaction.commit()
        """,
        fat,
        83,
    )

    results = recover_output_transactions(fat.out)

    assert [result.action for result in results] == ["cleaned_committed"]
    assert first.read_bytes() == b"new-first"
    assert second.read_bytes() == b"new-second"
    assert _recovered(fat.out) == []
    assert _workspaces(fat.out) == []
    assert _warnings(caplog) == []


def test_recovery_after_kill_while_writing_keeps_the_original(fat):
    final = fat.out / "result.tif"
    final.write_bytes(b"old")
    _run_child(
        """
        final = parent / "result.tif"
        transaction = OutputTransaction([final])
        transaction.staged_path(final).write_bytes(b"partial")
        os._exit(84)
        """,
        fat,
        84,
    )

    results = recover_output_transactions(fat.out)

    assert [result.action for result in results] == ["discarded_unstarted"]
    assert final.read_bytes() == b"old"
    assert _workspaces(fat.out) == []


# ---------------------------------------------------- foreign file at a name


def test_foreign_file_is_kept_and_other_originals_are_restored(fat):
    first, second, folder = _three_originals(fat.out)
    _run_child(_KILL_AFTER_FIRST_PROMOTION, fat, 81)
    second.write_bytes(b"foreign")

    results = recover_output_transactions(fat.out)

    assert [result.action for result in results] == ["rolled_back"]
    assert first.read_bytes() == b"old-first"
    assert (folder / "old.tif").read_bytes() == b"old-frame"
    assert second.read_bytes() == b"foreign"
    assert (fat.out / "second.avi.recovered").read_bytes() == b"old-second"
    assert _workspaces(fat.out) == []


def test_foreign_file_matching_size_and_time_is_kept_while_staged(fat):
    first, second, folder = _three_originals(fat.out)
    _run_child(_KILL_AFTER_FIRST_PROMOTION, fat, 81)
    (workspace,) = _workspaces(fat.out)
    stage = workspace / "new" / "0001-second.avi"
    # Another process writes a file that looks like the staged output by size
    # and time.  The staged output is still unpublished, so it is not ours.
    second.write_bytes(stage.read_bytes())
    staged = os.stat(stage)
    os.utime(second, ns=(staged.st_atime_ns, staged.st_mtime_ns))

    results = recover_output_transactions(fat.out)

    assert [result.action for result in results] == ["rolled_back"]
    assert second.read_bytes() == b"new-second"
    assert (fat.out / "second.avi.recovered").read_bytes() == b"old-second"
    assert first.read_bytes() == b"old-first"
    assert (folder / "old.tif").read_bytes() == b"old-frame"
    assert _workspaces(fat.out) == []


# ------------------------------------------------------------- real conflicts


@pytest.mark.parametrize("replacement", ["other-size", "same-size-later"])
def test_original_changed_while_writing_is_a_conflict(fat, replacement):
    final = fat.out / "result.tif"
    final.write_bytes(b"old")
    original = os.stat(final)

    with pytest.raises(OutputTransactionConflictError, match="Existing output changed"):
        with OutputTransaction([final]) as transaction:
            transaction.staged_path(final).write_bytes(b"new")
            final.unlink()
            if replacement == "other-size":
                final.write_bytes(b"replaced by another program")
            else:
                final.write_bytes(b"xyz")
                os.utime(final, ns=(original.st_atime_ns, original.st_mtime_ns + 5 * 10**9))
            transaction.commit()

    expected = b"replaced by another program" if replacement == "other-size" else b"xyz"
    assert final.read_bytes() == expected
    assert _workspaces(fat.out) == []
    assert _recovered(fat.out) == []


def test_output_replaced_right_after_publication_is_a_conflict(fat, monkeypatch):
    final = fat.out / "result.tif"
    final.write_bytes(b"old-output")

    def replace(path: Path) -> None:
        path.unlink()
        path.write_bytes(b"written by another program")

    _replace_after_rename(monkeypatch, "result.tif", replace)
    with pytest.raises(OutputTransactionConflictError, match="identity verification failed"):
        with OutputTransaction([final]) as transaction:
            transaction.staged_path(final).write_bytes(b"new-output")
            transaction.commit()

    assert final.read_bytes() == b"written by another program"
    assert (fat.out / "result.tif.recovered").read_bytes() == b"old-output"
    assert _workspaces(fat.out) == []


# ------------------------------------------------- IDs still decide on NTFS


def _real_volume_has_stable_ids(path: Path) -> bool:
    name = tx._filesystem_name(path)
    return name is not None and name.upper() in {"NTFS", "REFS"}


def _copy_with_same_time(path: Path) -> None:
    data = path.read_bytes()
    st = os.stat(path)
    path.unlink()
    path.write_bytes(data)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def test_ntfs_detects_a_copy_with_same_size_and_time(tmp_path, monkeypatch):
    if not _real_volume_has_stable_ids(tmp_path):
        pytest.skip("needs a volume with stable file IDs")
    final = tmp_path / "result.tif"
    _replace_after_rename(monkeypatch, "result.tif", _copy_with_same_time)

    with pytest.raises(OutputTransactionConflictError, match="identity verification failed"):
        with OutputTransaction([final]) as transaction:
            assert transaction._stable_ids is True
            transaction.staged_path(final).write_bytes(b"new-output")
            transaction.commit()

    assert final.read_bytes() == b"new-output"
    assert _workspaces(tmp_path) == []


def test_ntfs_detects_an_original_replaced_by_such_a_copy(tmp_path):
    if not _real_volume_has_stable_ids(tmp_path):
        pytest.skip("needs a volume with stable file IDs")
    final = tmp_path / "result.tif"
    final.write_bytes(b"old-output")

    with pytest.raises(OutputTransactionConflictError, match="Existing output changed"):
        with OutputTransaction([final]) as transaction:
            assert transaction._stable_ids is True
            transaction.staged_path(final).write_bytes(b"new-output")
            # Another program rewrites the original while the export runs.
            _copy_with_same_time(final)
            copy_id = os.stat(final).st_ino
            transaction.commit()

    assert os.stat(final).st_ino == copy_id
    assert final.read_bytes() == b"old-output"
    assert _recovered(tmp_path) == []
    assert _workspaces(tmp_path) == []


def test_ntfs_abort_keeps_a_backup_replaced_by_such_a_copy(tmp_path):
    if not _real_volume_has_stable_ids(tmp_path):
        pytest.skip("needs a volume with stable file IDs")
    final = tmp_path / "result.tif"
    final.write_bytes(b"old-output")

    with OutputTransaction([final]) as transaction:
        assert transaction._stable_ids is True
        transaction.staged_path(final).write_bytes(b"new-output")
        transaction.publish_pending()
        (backup,) = (transaction.workspace / "backup").iterdir()
        _copy_with_same_time(backup)
        transaction.abort()

    # The replaced backup is not ours, so it is kept beside the new output.
    assert final.read_bytes() == b"new-output"
    assert (tmp_path / "result.tif.recovered").read_bytes() == b"old-output"
    assert _workspaces(tmp_path) == []


def test_ntfs_recovery_keeps_a_copy_of_the_published_output(tmp_path, monkeypatch):
    env = _make_env(tmp_path, monkeypatch, "none")
    if not _real_volume_has_stable_ids(env.out):
        pytest.skip("needs a volume with stable file IDs")
    first, second, folder = _three_originals(env.out)
    _run_child(_KILL_AFTER_FIRST_PROMOTION, env, 81)
    _copy_with_same_time(first)

    results = recover_output_transactions(env.out)

    assert [result.action for result in results] == ["rolled_back"]
    assert first.read_bytes() == b"new-first"
    assert (env.out / "first.tif.recovered").read_bytes() == b"old-first"
    assert second.read_bytes() == b"old-second"
    assert (folder / "old.tif").read_bytes() == b"old-frame"


def test_size_and_time_volume_treats_such_a_copy_as_ours(fat):
    """Record the known limit: without IDs a same-size, same-time copy counts as ours."""

    first, second, folder = _three_originals(fat.out)
    _run_child(_KILL_AFTER_FIRST_PROMOTION, fat, 81)
    _copy_with_same_time(first)

    results = recover_output_transactions(fat.out)

    assert [result.action for result in results] == ["rolled_back"]
    _assert_three_restored(first, second, folder)
    assert _recovered(fat.out) == []


# ---------------------------------------------------------- journal unchanged


def test_journal_layout_is_unchanged(fat_or_plain):
    first = fat_or_plain.out / "first.tif"
    second = fat_or_plain.out / "second.avi"
    first.write_bytes(b"old-first")
    identity_keys = {"kind", "device", "inode", "size", "mtime_ns"}
    entry_keys = {
        "final_name", "stage_name", "backup_name", "had_original",
        "original_identity", "staged_identity",
    }
    top_keys = {"schema_version", "transaction_id", "parent", "phase", "entries"}

    with OutputTransaction([first, second]) as transaction:
        assert transaction._stable_ids is (fat_or_plain.mode == "none")
        transaction.staged_path(first).write_bytes(b"new-first")
        transaction.staged_path(second).write_bytes(b"new-second")
        transaction.publish_pending()
        journal = json.loads(
            (transaction.workspace / "transaction.json").read_text(encoding="utf-8")
        )
        transaction.finalize()

    assert set(journal) == top_keys
    assert journal["schema_version"] == 1
    assert journal["phase"] == "committed"
    assert [set(entry) for entry in journal["entries"]] == [entry_keys, entry_keys]
    assert set(journal["entries"][0]["original_identity"]) == identity_keys
    assert journal["entries"][1]["original_identity"] is None
    for entry in journal["entries"]:
        assert set(entry["staged_identity"]) == identity_keys


# ----------------------------------------------- name taken before the rename


def test_name_taken_before_publication_is_a_conflict(fat_or_plain, monkeypatch):
    first = fat_or_plain.out / "first.tif"
    second = fat_or_plain.out / "second.avi"
    first.write_bytes(b"old-first")
    real = tx._rename_without_overwrite

    def take_name_first(source, destination):
        if Path(destination).name == "second.avi":
            Path(destination).write_bytes(b"foreign")
        real(source, destination)

    monkeypatch.setattr(tx, "_rename_without_overwrite", take_name_first)
    with pytest.raises(OutputTransactionConflictError, match="during publication") as caught:
        with OutputTransaction([first, second]) as transaction:
            assert transaction._stable_ids is (fat_or_plain.mode == "none")
            transaction.staged_path(first).write_bytes(b"new-first")
            transaction.staged_path(second).write_bytes(b"new-second")
            transaction.commit()

    assert isinstance(caught.value.__cause__, FileExistsError)
    assert first.read_bytes() == b"old-first"
    assert second.read_bytes() == b"foreign"
    assert _recovered(fat_or_plain.out) == []
    assert _workspaces(fat_or_plain.out) == []
