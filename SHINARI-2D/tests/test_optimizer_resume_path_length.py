"""Check actual checkpoint filenames before starting a normal optimization."""
from __future__ import annotations

import os
from pathlib import Path
import shutil

import pytest
from PySide6.QtWidgets import QMessageBox

from src.core.simple_optimizer_resume import (
    Stage2ResumePathTooLongError, Stage2ResumeStore,
    canonical_sha256, fingerprint_stage2_input, longest_stage2_checkpoint_path,
    validate_stage2_checkpoint_path,
)
from tests.test_simple_optimizer_resume import (
    _PhysicalRecordingLoader, _checkpoint_record,
)


def _app_path(base: Path, length: int) -> Path:
    prefix = str(base / ('app' + str(length) + '_'))
    assert len(prefix) <= length, 'use a shorter pytest --basetemp for the path boundary test'
    return Path(prefix + 'a' * (length - len(prefix)))


def _cleanup_boundary_tree(application: Path, base: Path) -> None:
    """Do not leave artificial 259-character files in the Portable test tree."""
    target = application.resolve()
    resolved_base = base.resolve()
    assert target != resolved_base
    target.relative_to(resolved_base)
    if target.exists():
        shutil.rmtree(target)


@pytest.mark.skipif(os.name != 'nt', reason='Windows MAX_PATH boundary')
@pytest.mark.parametrize('app_length,accepted', [(168, True), (169, False), (170, False)])
def test_actual_checkpoint_files_near_normal_install_path_boundary(
    tmp_path_factory, app_length, accepted,
):
    base = tmp_path_factory.getbasetemp()
    application = _app_path(base, app_length)
    checkpoint_root = application / 'output/simple_optimizer/resume'
    contract = {'calculation_contract_version': 'stage2-full-recording/4'}
    longest = longest_stage2_checkpoint_path(
        checkpoint_root, max_target_index=1, run_name=canonical_sha256(contract)[:20])
    assert len(str(longest)) == app_length + 91
    try:
        loader = _PhysicalRecordingLoader(base / f'input_{app_length}', frame_count=2)
        identity = fingerprint_stage2_input(loader)
        if not accepted:
            with pytest.raises(Stage2ResumePathTooLongError) as error:
                Stage2ResumeStore(checkpoint_root, identity, contract, chunk_size=1)
            assert error.value.path == longest
            assert error.value.path_length == app_length + 91
            assert not application.exists()
            return
        store = Stage2ResumeStore(checkpoint_root, identity, contract, chunk_size=1)
        store.publish_chunk(
            (_checkpoint_record(1),), elapsed_seconds=0.25, expected_pair_count=1)
        loaded = store.load(expected_pair_count=1)
        assert len(loaded.records) == 1
        assert loaded.elapsed_seconds == 0.25
        record = store.chunks_dir / 'chunk_000001_000001/record.json'
        assert record.is_file() and len(str(record)) == 259
        assert not list(store.chunks_dir.glob('.tmp-*'))
    finally:
        _cleanup_boundary_tree(application, base)


@pytest.mark.skipif(os.name != 'nt', reason='Windows Portable path budget')
def test_new_checkpoint_paths_leave_room_for_portable_copy():
    # Estimate only: do not create this virtual 100-character installation.
    application = Path('C:/' + 'a' * 97)
    assert len(str(application)) == 100
    root = application / 'output/simple_optimizer/resume'
    longest = longest_stage2_checkpoint_path(root, max_target_index=999999)
    # Include the separator after the product root in the generated budget.
    suffix_units = len(str(longest)[len(str(application)):].encode('utf-16-le')) // 2
    total_units = len(str(longest).encode('utf-16-le')) // 2
    assert suffix_units <= 120
    assert total_units <= 220
    assert 259 - total_units >= 39


def test_selected_legacy_run_is_estimated_with_full_hash_name(tmp_path):
    root = tmp_path / 'resume'
    new = longest_stage2_checkpoint_path(root, max_target_index=1)
    legacy = longest_stage2_checkpoint_path(
        root, max_target_index=1, run_name='a' * 64)
    assert len(str(legacy)) == len(str(new)) + 44
    assert legacy.parent.parent.parent.name == 'a' * 64


@pytest.mark.skipif(os.name != 'nt', reason='Windows MAX_PATH boundary')
def test_existing_legacy_run_keeps_its_actual_long_path_validation(tmp_path_factory):
    base = tmp_path_factory.getbasetemp()
    application = _app_path(base, 125)
    root = application / 'output/simple_optimizer/resume'
    contract = {'test_contract': 'legacy-path-validation'}
    try:
        loader = _PhysicalRecordingLoader(base / 'legacy_input', frame_count=2)
        identity = fingerprint_stage2_input(loader)
        short = Stage2ResumeStore(root, identity, contract, chunk_size=1)
        legacy = root / short.contract_sha256
        shutil.copytree(short.run_dir, legacy)
        with pytest.raises(Stage2ResumePathTooLongError) as error:
            Stage2ResumeStore(root, identity, contract, chunk_size=1)
        assert error.value.path_length == 260
        assert error.value.path == longest_stage2_checkpoint_path(
            root, max_target_index=1, run_name=short.contract_sha256)
        assert tuple((legacy / 'chunks').iterdir()) == ()
    finally:
        _cleanup_boundary_tree(application, base)


def test_full_path_estimate_counts_actual_temporary_paths_and_large_frame_indices(tmp_path):
    root = tmp_path / 'resume'
    normal = longest_stage2_checkpoint_path(root, max_target_index=123)
    large = longest_stage2_checkpoint_path(root, max_target_index=1000000)
    assert normal.name == 'record.json'
    assert 'chunk_000123_000123' in str(normal)
    assert len(str(large)) == len(str(normal)) + 2
    # Both published and temporary chunk paths use the short run key.
    temporary = root / ('0' * 20) / 'chunks' / ('.tmp-' + '0' * 12) / 'record.json'
    assert len(str(temporary)) <= len(str(normal))


@pytest.mark.skipif(os.name != 'nt', reason='Windows MAX_PATH boundary')
def test_windows_limit_counts_utf16_units(tmp_path_factory):
    application = _app_path(tmp_path_factory.getbasetemp(), 168)
    root = application / 'output/simple_optimizer/resume'
    validate_stage2_checkpoint_path(root, max_target_index=1)
    # Replace one BMP character, preserving the Python character count.
    supplementary = Path(str(root).replace('app168_', '\U0001f600pp168_', 1))
    assert len(str(supplementary)) == len(str(root))
    with pytest.raises(Stage2ResumePathTooLongError) as error:
        validate_stage2_checkpoint_path(supplementary, max_target_index=1)
    assert error.value.path_length == 260


@pytest.mark.skipif(os.name != 'nt', reason='Windows MAX_PATH boundary')
def test_gui_rejects_overlong_resume_path_before_worker_or_result_reset(
    main_window, monkeypatch, tmp_path_factory,
):
    from src.gui import app_window as module
    from src.core import simple_optimizer_resume as resume
    class Loader:
        source_path = 'source.avi'
        closed = False
        def raw_total_frames(self):
            return 12
        def with_range(self, **kwargs):
            return self
        def close(self):
            self.closed = True
    loader = Loader()
    prior_loader = main_window._loader
    prior_result = object()
    main_window._loader = loader
    main_window._popt_stage2_result = prior_result
    before = main_window._preset_dict()
    output = _app_path(tmp_path_factory.getbasetemp(), 169) / 'output/simple_optimizer/resume'
    monkeypatch.setattr(module, '_workspace_output_path', lambda *_args: output)
    monkeypatch.setattr(module, '_PracticalOptWorker',
                        lambda *_a, **_k: pytest.fail('worker must not be created'))
    monkeypatch.setattr(resume, 'fingerprint_stage2_input',
                        lambda *_a, **_k: pytest.fail('input must not be hashed'))
    messages = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: messages.append(args[2]))
    try:
        main_window._toggle_practical_opt()
        assert main_window._popt_worker is None
        assert main_window._popt_stage2_result is prior_result
        assert main_window._preset_dict() == before
        assert loader.closed
        assert len(messages) == 1
        assert messages[0].count('\n') == 1
        assert 'アプリのフォルダを浅い場所へ移して' in messages[0]
        assert not output.exists()
    finally:
        main_window._loader = prior_loader
