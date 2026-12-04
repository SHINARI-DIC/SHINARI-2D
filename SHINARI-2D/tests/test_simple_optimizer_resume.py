from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

import src.core.simple_optimizer_resume as resume_module
import src.core.simple_optimizer_stage2 as stage2_module
from src.core.io_handler import ImageLoader
from src.core.optimizer_survey import PairSurveyEvidence, TileMatchEvidence
from src.core.simple_optimizer_resume import (
    Stage2CheckpointRecord,
    Stage2ResumeCheckpointError,
    Stage2ResumeError,
    Stage2ResumeStore,
    fingerprint_stage2_input,
)
from src.core.simple_optimizer_stage2 import (
    Stage2SimpleOptimizationCancelled,
    run_stage2_full_recording,
)


def _write_input_files(root: Path, count: int) -> tuple[Path, ...]:
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(int(count)):
        path = root / f"frame_{index:04d}.tif"
        path.write_bytes(f"selected-input-{index:04d}\n".encode("ascii"))
        paths.append(path)
    return tuple(paths)


class _PhysicalRecordingLoader:
    """Test loader with hashable source files and placeholder frames."""

    def __init__(
        self,
        source: Path,
        frame_count: int,
        *,
        start: int = 0,
        end: int | None = None,
        step: int = 1,
    ) -> None:
        self.source_path = Path(source)
        self.mode = "folder"
        self.start = int(start)
        self.end = int(end) if end is not None else int(frame_count)
        self.step = int(step)
        self._all_paths = _write_input_files(self.source_path, frame_count)
        self._selected_paths = self._all_paths[
            self.start:self.end:max(1, self.step)
        ]
        self._frames = tuple(
            f"frame-{index}"
            for index in range(self.start, self.end, max(1, self.step))
        )
        self.read_indices: list[int] = []

    def total_frames(self) -> int:
        return len(self._frames)

    def get_frame(self, index: int):
        self.read_indices.append(int(index))
        if 0 <= int(index) < len(self._frames):
            return self._frames[int(index)]
        return None

    def selected_source_files(self) -> tuple[Path, ...]:
        return tuple(self._selected_paths)


def _preliminary_report(*, search_range: int = 12, step_size: int = 5):
    rows = (
        (7, 9_950, 10_000),
        (9, 9_970, 10_000),
        (11, 10_000, 10_000),
    )
    return SimpleNamespace(
        cancelled=False,
        subset_results=tuple(
            SimpleNamespace(
                subset_size=subset,
                valid_point_count=valid,
                total_point_count=total,
                valid_point_ratio=valid / total,
                search_resolved=True,
                search_resolution_reason="within_reliable_edge_limit",
            )
            for subset, valid, total in rows
        ),
        comparison_step_size=int(step_size),
        search_range=int(search_range),
        timings=SimpleNamespace(total_seconds=1.25),
    )


def _tile(index: int) -> TileMatchEvidence:
    return TileMatchEvidence(
        x=float(index),
        y=float(index + 1),
        u=0.20,
        v=0.10,
        zncc=0.95,
        texture_std=12.0,
        peak_on_edge=False,
        valid=True,
    )


def _checkpoint_record(target_index: int) -> Stage2CheckpointRecord:
    target = int(target_index)

    def pair(reference_index: int) -> PairSurveyEvidence:
        return PairSurveyEvidence(
            reference_index=int(reference_index),
            target_index=target,
            tiles=(_tile(0),),
            coverage=1.0,
            median_zncc=0.95,
            edge_fraction=0.0,
            classification="local",
            classification_reason="deterministic-test-evidence",
            affine_components=(0.01, 0.0, 0.0, -0.01, 0.01, -0.01, 0.0),
            residual_median_px=0.08,
            residual_support_fraction=0.50,
            local_residual_threshold_px=0.06,
            rigid_null_residual_p95_px=0.01,
            evidence_state="active_classified",
            motion_median_px=0.20,
            motion_p95_px=0.30,
        )

    return Stage2CheckpointRecord(
        target_index=target,
        fixed_pair=pair(0),
        adjacent_pair=pair(target - 1),
        fixed_point_count=1,
        fixed_valid_point_count=1,
        adjacent_point_count=1,
        adjacent_valid_point_count=1,
    )


def _install_fake_dic(monkeypatch, *, on_process=None) -> list[tuple[int, str]]:
    process_calls: list[tuple[int, str]] = []

    class FakeEngine:
        instances: list["FakeEngine"] = []

        def __init__(self, params):
            self.instance_index = len(self.instances)
            self.params = params
            self.references = []
            self.closed = False
            self.instances.append(self)

        def set_reference_image(self, reference, roi=None):
            self.references.append((reference, roi))

        def process_frame(self, target):
            process_calls.append((self.instance_index, str(target)))
            if on_process is not None:
                on_process(self.instance_index, str(target))
            return SimpleNamespace(target=str(target))

        def close(self):
            self.closed = True

    def fake_adapter(
        _engine_result,
        *,
        reference_index,
        target_index,
        search_range,
        minimum_correlation,
        classification_config,
    ):
        assert int(search_range) >= 1
        assert float(minimum_correlation) == pytest.approx(0.60)
        assert classification_config.subpixel_method == "gaussian"
        tiles = tuple(_tile(index) for index in range(4))
        return PairSurveyEvidence(
            reference_index=int(reference_index),
            target_index=int(target_index),
            tiles=tiles,
            coverage=1.0,
            median_zncc=0.95,
            edge_fraction=0.0,
            classification="local",
            classification_reason="deterministic-test-evidence",
            affine_components=(0.01, 0.0, 0.0, -0.01, 0.01, -0.01, 0.0),
            residual_median_px=0.08,
            residual_support_fraction=0.50,
            local_residual_threshold_px=0.06,
            rigid_null_residual_p95_px=0.01,
            evidence_state="active_classified",
            motion_median_px=0.20,
            motion_p95_px=0.30,
        )

    monkeypatch.setattr(stage2_module, "DICEngine", FakeEngine)
    monkeypatch.setattr(
        stage2_module, "dic_result_to_pair_evidence", fake_adapter)
    return process_calls


def _run(
    loader: _PhysicalRecordingLoader,
    checkpoint_root: Path,
    *,
    roi=(2, 3, 40, 50),
    report=None,
    cancel_cb=None,
    progress_cb=None,
    input_identity=None,
):
    return run_stage2_full_recording(
        loader,
        roi,
        report or _preliminary_report(),
        worker_threads=2,
        checkpoint_root=checkpoint_root,
        checkpoint_chunk_size=64,
        cancel_cb=cancel_cb,
        progress_cb=progress_cb,
        input_identity=input_identity,
    )


def _run_direct(loader: _PhysicalRecordingLoader, *, roi=(2, 3, 40, 50)):
    return run_stage2_full_recording(
        loader,
        roi,
        _preliminary_report(),
        worker_threads=2,
    )


def _run_direct_scientific_projection(result) -> dict:
    """Exclude operational provenance and measured wall-clock time."""

    public = result.to_public_dict()
    return {
        "selected_subset_size_px": result.selected_subset_size_px,
        "comparison_step_size_px": result.comparison_step_size_px,
        "search_range_px": result.search_range_px,
        # Use the public JSON normalization so diagnostic NaN values compare as
        # explicit nulls instead of inheriting IEEE's NaN != NaN behaviour.
        "candidates": public["candidates"],
        "plateau_selection": public["plateau_selection"],
        "fixed_reference": public["fixed_reference"],
        "adjacent_reference": public["adjacent_reference"],
        "union_resolved_pair_count": result.union_resolved_pair_count,
        "union_resolved_pair_fraction": result.union_resolved_pair_fraction,
        "maximum_consecutive_both_unresolved_pairs": (
            result.maximum_consecutive_both_unresolved_pairs),
        "observed_active_deformation_classes": (
            result.observed_active_deformation_classes),
        "reference_mode_interpretation": result.reference_mode_interpretation,
        "technical_complete": result.technical_complete,
        "scientific_usable_for_stage3_design": (
            result.scientific_usable_for_stage3_design),
        "step2_passed": result.step2_passed,
    }


def _published_run_dirs(root: Path) -> tuple[Path, ...]:
    if not root.exists():
        return ()
    return tuple(sorted(
        path for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    ))


def _make_test_redirect(
    link: Path,
    target: Path,
    *,
    is_directory: bool,
    monkeypatch,
) -> None:
    """Create a symlink, or skip if creation fails."""

    try:
        link.symlink_to(target.resolve(), target_is_directory=is_directory)
        return
    except (NotImplementedError, OSError):
        pytest.skip("real symlink creation is unavailable; redirect detection was not tested")


def test_full_input_fingerprint_hashes_selected_files_but_not_outside_range(
    tmp_path: Path,
):
    source = tmp_path / "source"
    files = _write_input_files(source, 6)
    loader = ImageLoader.from_folder(
        str(source), start=1, end=5, step=2)

    first = fingerprint_stage2_input(loader)

    assert first.frame_count == 2
    assert tuple(item.label for item in first.files) == (
        files[1].name,
        files[3].name,
    )
    assert tuple(item.sha256 for item in first.files) == tuple(
        hashlib.sha256(files[index].read_bytes()).hexdigest()
        for index in (1, 3)
    )

    files[0].write_bytes(b"outside-range-file-was-changed\n")
    files[4].write_bytes(b"another-outside-range-change\n")
    outside_changed = fingerprint_stage2_input(loader)
    assert outside_changed.content_sha256 == first.content_sha256

    files[3].write_bytes(b"selected-file-content-was-changed\n")
    selected_changed = fingerprint_stage2_input(loader)
    assert selected_changed.content_sha256 != first.content_sha256


def test_new_run_uses_short_name_and_retains_full_hash_in_every_envelope(tmp_path):
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=2)
    identity = fingerprint_stage2_input(loader)
    store = Stage2ResumeStore(
        tmp_path / "resume", identity, {"test_contract": "short-name"}, chunk_size=1)
    assert len(store.contract_sha256) == 64
    assert store.run_dir.name == store.contract_sha256[:20]
    chunk = store.publish_chunk(
        (_checkpoint_record(1),), elapsed_seconds=0.25, expected_pair_count=1)
    store.publish_completion((chunk.self_sha256,), pair_count=1)
    for path in store.run_dir.rglob("*.json"):
        envelope = json.loads(path.read_text(encoding="utf-8"))
        assert envelope["contract_sha256"] == store.contract_sha256
    assert len(store.load(expected_pair_count=1).records) == 1


def test_existing_full_hash_run_is_resumed_in_preference_to_short_name(tmp_path):
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=3)
    identity = fingerprint_stage2_input(loader)
    root = tmp_path / "resume"
    contract = {"test_contract": "legacy-resume"}
    short_store = Stage2ResumeStore(root, identity, contract, chunk_size=1)
    first = short_store.publish_chunk(
        (_checkpoint_record(1),), elapsed_seconds=0.25, expected_pair_count=2)
    legacy = root / short_store.contract_sha256
    shutil.copytree(short_store.run_dir, legacy)
    header_bytes = (legacy / "contract.json").read_bytes()

    resumed = Stage2ResumeStore(root, identity, contract, chunk_size=1)
    assert resumed.run_dir == legacy
    assert resumed.load(expected_pair_count=2).chunk_sha256 == (first.self_sha256,)
    second = resumed.publish_chunk(
        (_checkpoint_record(2),), elapsed_seconds=0.50, expected_pair_count=2)
    resumed.publish_completion((first.self_sha256, second.self_sha256), pair_count=2)
    assert len(resumed.load(expected_pair_count=2).records) == 2
    assert len(short_store.load(expected_pair_count=2).records) == 1
    assert (legacy / "contract.json").read_bytes() == header_bytes


def test_short_run_hash_prefix_collision_is_rejected_without_writing(
    tmp_path, monkeypatch,
):
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=2)
    identity = fingerprint_stage2_input(loader)
    root = tmp_path / "resume"
    first = Stage2ResumeStore(root, identity, {"test_contract": "first"}, chunk_size=1)
    first.publish_chunk(
        (_checkpoint_record(1),), elapsed_seconds=0.25, expected_pair_count=1)
    before = {path.relative_to(root): path.read_bytes()
              for path in root.rglob("*") if path.is_file()}
    second_contract = {"test_contract": "different-contract-same-prefix"}
    other_tail = "1" * 44 if first.contract_sha256[20:] != "1" * 44 else "2" * 44
    colliding_hash = first.contract_sha256[:20] + other_tail
    original_hash = resume_module.canonical_sha256

    def hash_with_prefix_collision(value):
        return colliding_hash if value == second_contract else original_hash(value)

    monkeypatch.setattr(resume_module, "canonical_sha256", hash_with_prefix_collision)
    with pytest.raises(Stage2ResumeCheckpointError, match="contract"):
        Stage2ResumeStore(root, identity, second_contract, chunk_size=1)
    assert {path.relative_to(root): path.read_bytes()
            for path in root.rglob("*") if path.is_file()} == before
    assert _published_run_dirs(root) == (first.run_dir,)


def test_invalid_legacy_run_is_not_bypassed_by_valid_short_run(tmp_path):
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=2)
    identity = fingerprint_stage2_input(loader)
    root = tmp_path / "resume"
    contract = {"test_contract": "invalid-legacy-must-not-be-ignored"}
    short_store = Stage2ResumeStore(root, identity, contract, chunk_size=1)
    legacy = root / short_store.contract_sha256
    shutil.copytree(short_store.run_dir, legacy)
    (legacy / "contract.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(Stage2ResumeCheckpointError):
        Stage2ResumeStore(root, identity, contract, chunk_size=1)
    assert (legacy / "contract.json").read_text(encoding="utf-8") == "{broken"
    assert (short_store.run_dir / "contract.json").is_file()


def test_repeated_identical_chunk_publication_reuses_first_elapsed_time(
    tmp_path: Path,
):
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=2)
    identity = fingerprint_stage2_input(loader)
    store = Stage2ResumeStore(
        tmp_path / "resume",
        identity,
        {"test_contract": "concurrent-identical-publication"},
        chunk_size=1,
    )
    fixed_pair = PairSurveyEvidence(
        reference_index=0,
        target_index=1,
        tiles=(_tile(0),),
        coverage=1.0,
        median_zncc=0.95,
        edge_fraction=0.0,
        classification="local",
        classification_reason="deterministic-test-evidence",
        affine_components=(0.01, 0.0, 0.0, -0.01, 0.01, -0.01, 0.0),
        residual_median_px=0.08,
        residual_support_fraction=0.50,
        local_residual_threshold_px=0.06,
        rigid_null_residual_p95_px=0.01,
        evidence_state="active_classified",
        motion_median_px=0.20,
        motion_p95_px=0.30,
    )
    record = Stage2CheckpointRecord(
        target_index=1,
        fixed_pair=fixed_pair,
        adjacent_pair=fixed_pair,
        fixed_point_count=1,
        fixed_valid_point_count=1,
        adjacent_point_count=1,
        adjacent_valid_point_count=1,
    )

    winning = store.publish_chunk(
        (record,), elapsed_seconds=1.0, expected_pair_count=1)
    losing = store.publish_chunk(
        (record,), elapsed_seconds=2.0, expected_pair_count=1)

    assert losing.self_sha256 == winning.self_sha256
    assert losing.elapsed_seconds == pytest.approx(1.0)
    loaded = store.load(expected_pair_count=1)
    assert loaded.elapsed_seconds == pytest.approx(1.0)
    assert loaded.chunk_sha256 == (winning.self_sha256,)


def test_load_retries_when_another_store_finishes_during_validation(
    tmp_path: Path,
    monkeypatch,
):
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=3)
    identity = fingerprint_stage2_input(loader)
    contract = {"test_contract": "concurrent-load-snapshot-retry"}
    store = Stage2ResumeStore(
        tmp_path / "resume", identity, contract, chunk_size=1)
    concurrent_store = Stage2ResumeStore(
        tmp_path / "resume", identity, contract, chunk_size=1)
    first = store.publish_chunk(
        (_checkpoint_record(1),), elapsed_seconds=1.0,
        expected_pair_count=2,
    )
    first_record_path = (
        store.chunks_dir / "chunk_000001_000001" / "record.json")
    original_read_json = resume_module._read_json
    state = {"published": False, "first_record_reads": 0, "second": None}

    def read_json_while_other_run_finishes(path: Path):
        current = Path(path)
        if current == first_record_path:
            state["first_record_reads"] += 1
            if not state["published"]:
                state["published"] = True
                second = concurrent_store.publish_chunk(
                    (_checkpoint_record(2),), elapsed_seconds=2.0,
                    expected_pair_count=2,
                )
                state["second"] = second
                concurrent_store.publish_completion(
                    (first.self_sha256, second.self_sha256), pair_count=2)
        return original_read_json(current)

    monkeypatch.setattr(
        resume_module, "_read_json", read_json_while_other_run_finishes)

    loaded = store.load(expected_pair_count=2)

    second = state["second"]
    assert second is not None
    assert state["first_record_reads"] == 2
    assert tuple(record.target_index for record in loaded.records) == (1, 2)
    assert loaded.elapsed_seconds == pytest.approx(3.0)
    assert loaded.chunk_sha256 == (
        first.self_sha256,
        second.self_sha256,
    )


@pytest.mark.parametrize("header_name", ("contract.json", "input_manifest.json"))
def test_corrupt_run_header_is_rejected_without_creating_chunks_directory(
    tmp_path: Path,
    header_name: str,
):
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=2)
    identity = fingerprint_stage2_input(loader)
    root = tmp_path / "resume"
    contract = {"test_contract": "corrupt-header-must-remain-untouched"}
    original = Stage2ResumeStore(root, identity, contract, chunk_size=1)
    original.chunks_dir.rmdir()
    damaged_header = original.run_dir / header_name
    damaged_header.write_text("{not-json", encoding="utf-8")

    with pytest.raises(Stage2ResumeCheckpointError):
        Stage2ResumeStore(root, identity, contract, chunk_size=1)

    assert not original.chunks_dir.exists()
    assert damaged_header.read_text(encoding="utf-8") == "{not-json"


@pytest.mark.parametrize("operation", ("load", "publish"))
def test_null_elapsed_time_is_rejected_by_load_and_existing_chunk_publish(
    tmp_path: Path,
    operation: str,
):
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=2)
    identity = fingerprint_stage2_input(loader)
    store = Stage2ResumeStore(
        tmp_path / "resume",
        identity,
        {"test_contract": "null-elapsed-time-is-invalid"},
        chunk_size=1,
    )
    record = _checkpoint_record(1)
    store.publish_chunk(
        (record,), elapsed_seconds=1.0, expected_pair_count=1)
    record_path = (
        store.chunks_dir / "chunk_000001_000001" / "record.json")
    envelope = json.loads(record_path.read_text(encoding="utf-8"))
    envelope["payload"]["elapsed_seconds"] = None
    envelope["self_sha256"] = resume_module.canonical_sha256({
        "schema": envelope["schema"],
        "contract_sha256": envelope["contract_sha256"],
        "payload": envelope["payload"],
    })
    record_path.write_text(
        json.dumps(envelope, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(Stage2ResumeCheckpointError, match="elapsed"):
        if operation == "load":
            store.load(expected_pair_count=1)
        else:
            store.publish_chunk(
                (record,), elapsed_seconds=2.0, expected_pair_count=1)

    saved = json.loads(record_path.read_text(encoding="utf-8"))
    assert saved["payload"]["elapsed_seconds"] is None


def test_input_changed_during_analysis_is_rejected_before_chunk_publication(
    tmp_path: Path,
    monkeypatch,
):
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=3)
    changed = {"done": False}

    def change_selected_input(_engine_index: int, _target: str) -> None:
        if not changed["done"]:
            loader.selected_source_files()[1].write_bytes(
                b"input-was-changed-during-analysis\n")
            changed["done"] = True

    _install_fake_dic(monkeypatch, on_process=change_selected_input)
    checkpoint_root = tmp_path / "resume"

    with pytest.raises(Stage2ResumeError, match="input changed during analysis"):
        _run(loader, checkpoint_root)

    run_dir, = _published_run_dirs(checkpoint_root)
    assert tuple((run_dir / "chunks").iterdir()) == ()
    assert not (run_dir / "completion").exists()


def test_selected_range_changed_during_analysis_is_rejected_before_publication(
    tmp_path: Path,
    monkeypatch,
):
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=3)
    changed = {"done": False}

    def change_selected_range(_engine_index: int, _target: str) -> None:
        if not changed["done"]:
            loader.step = 2
            changed["done"] = True

    calls = _install_fake_dic(monkeypatch, on_process=change_selected_range)
    checkpoint_root = tmp_path / "resume"

    with pytest.raises(
        Stage2ResumeError,
        match="input identity does not describe the current loader selection",
    ):
        _run(loader, checkpoint_root)

    assert calls
    run_dir, = _published_run_dirs(checkpoint_root)
    assert tuple((run_dir / "chunks").iterdir()) == ()
    assert not (run_dir / "completion").exists()


def test_external_input_identity_must_match_current_loader_selection(
    tmp_path: Path,
    monkeypatch,
):
    calls = _install_fake_dic(monkeypatch)
    first_loader = _PhysicalRecordingLoader(
        tmp_path / "input-a", frame_count=3)
    other_loader = _PhysicalRecordingLoader(
        tmp_path / "input-b", frame_count=3)
    first_identity = fingerprint_stage2_input(first_loader)

    with pytest.raises(
        Stage2ResumeError,
        match="input identity does not describe the current loader selection",
    ):
        _run(
            other_loader,
            tmp_path / "resume",
            input_identity=first_identity,
        )

    assert calls == []
    assert _published_run_dirs(tmp_path / "resume") == ()


def test_final_progress_cancellation_keeps_chunks_without_publishing_completion(
    tmp_path: Path,
    monkeypatch,
):
    calls = _install_fake_dic(monkeypatch)
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=3)
    checkpoint_root = tmp_path / "resume"
    cancelled = {"value": False}

    def progress(current: int, total: int) -> None:
        if int(current) == int(total):
            cancelled["value"] = True

    with pytest.raises(
        Stage2SimpleOptimizationCancelled,
        match="full-recording analysis was cancelled",
    ):
        _run(
            loader,
            checkpoint_root,
            progress_cb=progress,
            cancel_cb=lambda: cancelled["value"],
        )

    run_dir, = _published_run_dirs(checkpoint_root)
    assert tuple(path.name for path in (run_dir / "chunks").iterdir()) == (
        "chunk_000001_000002",
    )
    assert not (run_dir / "completion").exists()

    calls.clear()
    resumed = _run(loader, checkpoint_root)
    assert calls == []
    assert resumed.technical_complete
    assert (run_dir / "completion" / "record.json").is_file()


def test_cancellation_during_summary_prevents_completion_publication(
    tmp_path: Path,
    monkeypatch,
):
    _install_fake_dic(monkeypatch)
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=3)
    checkpoint_root = tmp_path / "resume"
    cancelled = {"value": False}
    original_summarize = stage2_module._summarize_mode

    def summarize_then_cancel(*args, **kwargs):
        summary = original_summarize(*args, **kwargs)
        cancelled["value"] = True
        return summary

    monkeypatch.setattr(stage2_module, "_summarize_mode", summarize_then_cancel)

    with pytest.raises(
        Stage2SimpleOptimizationCancelled,
        match="full-recording analysis was cancelled",
    ):
        _run(
            loader,
            checkpoint_root,
            cancel_cb=lambda: cancelled["value"],
        )

    run_dir, = _published_run_dirs(checkpoint_root)
    assert tuple(path.name for path in (run_dir / "chunks").iterdir()) == (
        "chunk_000001_000002",
    )
    assert not (run_dir / "completion").exists()


def test_checkpoint_names_accept_indices_at_and_above_one_million():
    match = resume_module._CHUNK_NAME.fullmatch(
        "chunk_999937_1000000")
    assert match is not None
    assert match.groups() == ("999937", "1000000")


@pytest.mark.parametrize(
    ("frame_count", "expected_chunk_names"),
    (
        (65, ("chunk_000001_000064",)),
        (66, ("chunk_000001_000064", "chunk_000065_000065")),
    ),
)
def test_checkpoint_boundaries_are_exact_at_64_and_65_targets(
    tmp_path: Path,
    monkeypatch,
    frame_count: int,
    expected_chunk_names: tuple[str, ...],
):
    calls = _install_fake_dic(monkeypatch)
    loader = _PhysicalRecordingLoader(
        tmp_path / "input", frame_count=frame_count)
    result = _run(loader, tmp_path / "resume")

    run_dirs = _published_run_dirs(tmp_path / "resume")
    assert len(run_dirs) == 1
    chunks_dir = run_dirs[0] / "chunks"
    assert tuple(sorted(path.name for path in chunks_dir.iterdir())) == (
        expected_chunk_names)
    assert len(calls) == 2 * (frame_count - 1)
    assert result.checkpoint_chunk_size == 64
    assert result.checkpoint_chunk_count == len(expected_chunk_names)
    assert len(result.checkpoint_chunk_sha256) == len(expected_chunk_names)
    assert (run_dirs[0] / "completion" / "record.json").is_file()


def test_cancel_then_resume_reuses_complete_chunk_and_matches_fresh_result_projection(
    tmp_path: Path,
    monkeypatch,
):
    calls = _install_fake_dic(monkeypatch)
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=66)
    checkpoint_root = tmp_path / "resume"
    completed_progress = {"value": 0}

    def progress(current: int, _total: int) -> None:
        completed_progress["value"] = int(current)

    def cancel_after_first_published_chunk() -> bool:
        return completed_progress["value"] >= 64

    with pytest.raises(
        Stage2SimpleOptimizationCancelled,
        match="full-recording analysis was cancelled",
    ):
        _run(
            loader,
            checkpoint_root,
            cancel_cb=cancel_after_first_published_chunk,
            progress_cb=progress,
        )

    run_dir, = _published_run_dirs(checkpoint_root)
    assert tuple(path.name for path in (run_dir / "chunks").iterdir()) == (
        "chunk_000001_000064",
    )
    assert not (run_dir / "completion").exists()
    assert len(calls) == 2 * 64

    calls.clear()
    resumed = _run(loader, checkpoint_root)
    assert len(calls) == 2
    assert {target for _engine, target in calls} == {"frame-65"}
    assert tuple(sorted(
        path.name for path in (run_dir / "chunks").iterdir()
    )) == (
        "chunk_000001_000064",
        "chunk_000065_000065",
    )
    assert (run_dir / "completion" / "record.json").is_file()

    calls.clear()
    loaded_again = _run(loader, checkpoint_root)
    assert calls == [], "a fully saved run must not invoke DIC again"
    assert loaded_again.checkpoint_chunk_sha256 == resumed.checkpoint_chunk_sha256

    calls.clear()
    uninterrupted = _run_direct(loader)
    assert len(calls) == 2 * 65
    assert _run_direct_scientific_projection(resumed) == (
        _run_direct_scientific_projection(uninterrupted))
    assert _run_direct_scientific_projection(loaded_again) == (
        _run_direct_scientific_projection(uninterrupted))


def test_roi_search_range_and_selected_input_changes_do_not_reuse_saved_chunks(
    tmp_path: Path,
    monkeypatch,
):
    calls = _install_fake_dic(monkeypatch)
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=4)
    checkpoint_root = tmp_path / "resume"

    original = _run(loader, checkpoint_root)
    assert len(calls) == 6

    calls.clear()
    exact_repeat = _run(loader, checkpoint_root)
    assert calls == []
    assert exact_repeat.run_contract_sha256 == original.run_contract_sha256

    calls.clear()
    changed_roi = _run(loader, checkpoint_root, roi=(3, 3, 40, 50))
    assert len(calls) == 6
    assert changed_roi.run_contract_sha256 != original.run_contract_sha256

    calls.clear()
    changed_settings = _run(
        loader,
        checkpoint_root,
        report=_preliminary_report(search_range=14),
    )
    assert len(calls) == 6
    assert changed_settings.run_contract_sha256 not in {
        original.run_contract_sha256,
        changed_roi.run_contract_sha256,
    }

    calls.clear()
    loader.selected_source_files()[2].write_bytes(
        b"the-selected-input-bytes-have-changed\n")
    changed_input = _run(loader, checkpoint_root)
    assert len(calls) == 6
    assert changed_input.input_content_sha256 != original.input_content_sha256
    assert changed_input.run_contract_sha256 not in {
        original.run_contract_sha256,
        changed_roi.run_contract_sha256,
        changed_settings.run_contract_sha256,
    }
    assert len(_published_run_dirs(checkpoint_root)) == 4


@pytest.mark.parametrize("damage", ("malformed_json", "bad_self_hash"))
def test_corrupt_or_self_hash_mismatched_chunk_is_rejected_before_dic(
    tmp_path: Path,
    monkeypatch,
    damage: str,
):
    calls = _install_fake_dic(monkeypatch)
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=4)
    checkpoint_root = tmp_path / "resume"
    _run(loader, checkpoint_root)
    calls.clear()

    run_dir, = _published_run_dirs(checkpoint_root)
    chunk_record, = tuple((run_dir / "chunks").glob("*/record.json"))
    if damage == "malformed_json":
        chunk_record.write_text("{not-json", encoding="utf-8")
    else:
        value = json.loads(chunk_record.read_text(encoding="utf-8"))
        value["self_sha256"] = "0" * 64
        chunk_record.write_text(
            json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )

    with pytest.raises(Stage2ResumeCheckpointError):
        _run(loader, checkpoint_root)
    assert calls == [], "corrupt saved evidence must fail before DIC processing"
    assert chunk_record.exists(), "corrupt evidence must not be overwritten or deleted"


def test_null_chunk_elapsed_is_rejected_even_with_a_matching_self_hash(
    tmp_path: Path,
    monkeypatch,
):
    """Check rejection of null elapsed time despite a recomputed chunk hash."""

    calls = _install_fake_dic(monkeypatch)
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=4)
    checkpoint_root = tmp_path / "resume"
    _run(loader, checkpoint_root)
    calls.clear()

    run_dir, = _published_run_dirs(checkpoint_root)
    chunk_record, = tuple((run_dir / "chunks").glob("*/record.json"))
    value = json.loads(chunk_record.read_text(encoding="utf-8"))
    value["payload"]["elapsed_seconds"] = None
    value["self_sha256"] = resume_module.canonical_sha256({
        "schema": value["schema"],
        "contract_sha256": value["contract_sha256"],
        "payload": value["payload"],
    })
    chunk_record.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        Stage2ResumeCheckpointError,
        match="elapsed time is missing",
    ):
        _run(loader, checkpoint_root)
    assert calls == []


def test_redirecting_checkpoint_ancestor_is_rejected_before_root_creation(
    tmp_path: Path,
    monkeypatch,
):
    """Check ancestor redirect rejection before creating the checkpoint root."""

    calls = _install_fake_dic(monkeypatch)
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=4)
    actual_parent = tmp_path / "actual_parent"
    actual_parent.mkdir()
    redirected_parent = tmp_path / "redirected_parent"
    _make_test_redirect(
        redirected_parent,
        actual_parent,
        is_directory=True,
        monkeypatch=monkeypatch,
    )
    checkpoint_root = redirected_parent / "new_resume"

    with pytest.raises(
        Stage2ResumeCheckpointError,
        match="symbolic link or directory junction",
    ):
        _run(loader, checkpoint_root)

    assert calls == []
    assert not (actual_parent / "new_resume").exists()
    assert not checkpoint_root.exists()


@pytest.mark.parametrize(
    "redirected_component",
    ("run", "chunks", "chunk", "completion", "record"),
)
def test_redirecting_published_checkpoint_components_are_rejected_before_dic(
    tmp_path: Path,
    monkeypatch,
    redirected_component: str,
):
    """Check redirect rejection for the five selected checkpoint components."""

    calls = _install_fake_dic(monkeypatch)
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=4)
    checkpoint_root = tmp_path / "resume"
    _run(loader, checkpoint_root)
    calls.clear()

    run_dir, = _published_run_dirs(checkpoint_root)
    chunk_dir, = tuple((run_dir / "chunks").glob("chunk_*"))
    paths = {
        "run": run_dir,
        "chunks": run_dir / "chunks",
        "chunk": chunk_dir,
        "completion": run_dir / "completion",
        "record": chunk_dir / "record.json",
    }
    original = paths[redirected_component]
    is_directory = original.is_dir()
    target = tmp_path / f"redirect_target_{redirected_component}"
    original.rename(target)
    _make_test_redirect(
        original,
        target,
        is_directory=is_directory,
        monkeypatch=monkeypatch,
    )

    with pytest.raises(
        Stage2ResumeCheckpointError,
        match="symbolic link or directory junction|resolves outside",
    ):
        _run(loader, checkpoint_root)
    assert calls == []


@pytest.mark.parametrize("legacy_completed_targets", (64, 65))
def test_legacy_contract_restarts_both_modes_without_modifying_old_records(
    tmp_path: Path,
    monkeypatch,
    legacy_completed_targets: int,
):
    """A new calculation contract must never mix old and new pair statistics."""

    old_version = "stage2-full-recording/3"
    new_version = "stage2-full-recording/4"
    assert resume_module.STAGE2_CALCULATION_CONTRACT_VERSION == new_version
    loader = _PhysicalRecordingLoader(tmp_path / "input", frame_count=66)
    checkpoint_root = tmp_path / "resume"

    def file_hashes(root: Path) -> dict[str, str]:
        return {
            path.relative_to(root).as_posix(): hashlib.sha256(
                path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()
        }

    input_hashes = file_hashes(loader.source_path)
    old_result = None
    with monkeypatch.context() as legacy_patch:
        legacy_patch.setattr(
            resume_module, "STAGE2_CALCULATION_CONTRACT_VERSION", old_version)
        old_calls = _install_fake_dic(legacy_patch)
        original_adapter = stage2_module.dic_result_to_pair_evidence

        def one_point_adapter(*args, **kwargs):
            pair = original_adapter(*args, **kwargs)
            return dataclasses.replace(pair, tiles=pair.tiles[:1])

        legacy_patch.setattr(
            stage2_module, "dic_result_to_pair_evidence", one_point_adapter)
        completed_progress = {"value": 0}

        def progress(current: int, _total: int) -> None:
            completed_progress["value"] = int(current)

        if legacy_completed_targets == 64:
            with pytest.raises(
                Stage2SimpleOptimizationCancelled,
                match="full-recording analysis was cancelled",
            ):
                _run(
                    loader,
                    checkpoint_root,
                    progress_cb=progress,
                    cancel_cb=lambda: completed_progress["value"] >= 64,
                )
        else:
            old_result = _run(loader, checkpoint_root)
            assert old_result.fixed_reference.point_count == 65
            assert old_result.adjacent_reference.point_count == 65
        assert len(old_calls) == 2 * legacy_completed_targets

    old_dir, = _published_run_dirs(checkpoint_root)
    old_contract = json.loads((old_dir / "contract.json").read_text("utf-8"))
    assert old_contract["payload"]["calculation_contract_version"] == old_version
    expected_chunks = ("chunk_000001_000064",)
    if legacy_completed_targets == 65:
        expected_chunks += ("chunk_000065_000065",)
    assert tuple(sorted(path.name for path in (old_dir / "chunks").iterdir())) == expected_chunks
    assert (old_dir / "completion" / "record.json").is_file() is (
        legacy_completed_targets == 65)
    for path in (old_dir / "chunks").glob("*/record.json"):
        records = json.loads(path.read_text("utf-8"))["payload"]["records"]
        assert all(record["fixed_point_count"] == 1 for record in records)
        assert all(record["adjacent_point_count"] == 1 for record in records)
    old_hashes = file_hashes(old_dir)
    assert {"contract.json", "input_manifest.json"} <= set(old_hashes)

    calls = _install_fake_dic(monkeypatch)
    new_engine = stage2_module.DICEngine
    assert resume_module.STAGE2_CALCULATION_CONTRACT_VERSION == new_version
    result = _run(loader, checkpoint_root)

    assert calls == [
        (engine_index, f"frame-{target}")
        for target in range(1, 66) for engine_index in (0, 1)
    ], "both modes must recompute all 65 targets, once each"
    assert len(new_engine.instances) == 2
    fixed_engine, adjacent_engine = new_engine.instances
    assert fixed_engine.references == [("frame-0", (2, 3, 40, 50))]
    assert adjacent_engine.references == [
        (f"frame-{index}", (2, 3, 40, 50)) for index in range(65)
    ]
    assert fixed_engine.closed and adjacent_engine.closed
    for summary in (result.fixed_reference, result.adjacent_reference):
        assert summary.pair_count == 65
        assert summary.point_count == 260
        assert summary.valid_point_count == 260
    if old_result is not None:
        assert _run_direct_scientific_projection(result) != (
            _run_direct_scientific_projection(old_result))
    assert result.calculation_contract_version == new_version
    assert result.schema == "shinari/simple-optimizer-stage2-result/2"
    defaulted = type(result)(**{
        field.name: getattr(result, field.name)
        for field in dataclasses.fields(result)
        if field.init and field.name != "calculation_contract_version"
    })
    assert defaulted.calculation_contract_version == new_version

    new_dirs = set(_published_run_dirs(checkpoint_root)) - {old_dir}
    assert len(new_dirs) == 1
    new_dir, = new_dirs
    assert new_dir != old_dir
    assert Path(result.checkpoint_run_path) == new_dir
    new_contract = json.loads((new_dir / "contract.json").read_text("utf-8"))
    assert new_contract["payload"]["calculation_contract_version"] == new_version
    assert new_contract["contract_sha256"] != old_contract["contract_sha256"]
    assert tuple(sorted(path.name for path in (new_dir / "chunks").iterdir())) == (
        "chunk_000001_000064", "chunk_000065_000065")
    assert (new_dir / "completion" / "record.json").is_file()
    assert result.checkpoint_chunk_count == 2
    assert len(result.checkpoint_chunk_sha256) == 2
    assert file_hashes(old_dir) == old_hashes
    assert file_hashes(loader.source_path) == input_hashes

    calls.clear()
    loaded_again = _run(loader, checkpoint_root)
    assert calls == [], "a completed /4 run must not invoke DIC again"
    assert len(new_engine.instances) == 2
    assert loaded_again.calculation_contract_version == new_version
    assert loaded_again.checkpoint_run_path == result.checkpoint_run_path
    assert loaded_again.checkpoint_chunk_sha256 == result.checkpoint_chunk_sha256
    assert _run_direct_scientific_projection(loaded_again) == (
        _run_direct_scientific_projection(result))
    assert set(_published_run_dirs(checkpoint_root)) == {old_dir, new_dir}
    assert file_hashes(old_dir) == old_hashes
    assert file_hashes(loader.source_path) == input_hashes
