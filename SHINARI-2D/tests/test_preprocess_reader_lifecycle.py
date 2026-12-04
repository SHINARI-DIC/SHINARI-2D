"""Reader ownership, temporal boundary and malformed recovery regression tests."""
import numpy as np
import pytest
import tifffile
from src.preprocess.stack_io import ImageStack, ImageDecoderUnavailableError, _imread_unchanged
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.steps.temporal_average import TemporalAverageStep
from src.preprocess import output_transaction as transaction

@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("mode", ["centered", "trailing"])
def test_temporal_stream_matches_full_stack_at_both_boundaries(count, mode):
    values = np.arange(7 * 6, dtype=np.float32).reshape(7, 2, 3)
    step = TemporalAverageStep(n_frames=count, mode=mode)
    expected = step.apply(values, {})
    frames = ImageStack(values)
    received = []
    ProcessingPipeline([step]).apply_streaming_with_temporal(
        frames, {}, on_frame=lambda index, frame, context: received.append((index, frame.copy())))
    assert [item[0] for item in received] == list(range(7))
    np.testing.assert_allclose(np.stack([item[1] for item in received]), expected)


def test_close_releases_single_page_tiff_mapping_without_reading_retained_view(tmp_path):
    source = tmp_path / "frame.tif"
    tifffile.imwrite(source, np.ones((4, 5), dtype=np.float32))
    stack = ImageStack.from_path(source)
    view = stack.get_frame(0)
    mapping = stack.data._mmap
    copied = view.copy()
    stack.close()
    assert mapping.closed
    stack.close()
    np.testing.assert_array_equal(copied, 1)
    for access in (lambda: stack.get_frame(0), stack.to_array):
        with pytest.raises(ValueError, match="closed"):
            access()


@pytest.mark.parametrize("as_stack", [False, True])
def test_actual_tifffile_missing_decoder_valueerror_is_classified(tmp_path, monkeypatch, as_stack):
    source = tmp_path / "compressed.tif"
    tifffile.imwrite(source, np.ones((4, 5), dtype=np.uint8), compression="lzw")
    original = type(tifffile.TIFF.DECOMPRESSORS).__getitem__
    def missing(self, key):
        if key == 5:
            raise KeyError("<COMPRESSION.LZW: 5> requires the 'imagecodecs' package")
        return original(self, key)
    monkeypatch.setattr(type(tifffile.TIFF.DECOMPRESSORS), "__getitem__", missing)
    with pytest.raises(ImageDecoderUnavailableError):
        if as_stack:
            ImageStack.from_path(source, lazy=False)
        else:
            _imread_unchanged(source)


def test_unhashable_journal_identity_kind_raises_recovery_error(tmp_path):
    workspace = tmp_path / (".shinari-output-transaction-" + "a" * 32)
    data = {"schema_version": 1, "transaction_id": "a" * 32,
            "parent": str(tmp_path), "phase": "writing", "entries": [{
                "final_name": "result.tif", "stage_name": "new/0000-result.tif",
                "backup_name": "backup/0000-result.tif", "had_original": True,
                "original_identity": {"kind": [], "device": 0, "inode": 0, "size": 0, "mtime_ns": 0}}]}
    with pytest.raises(transaction.OutputTransactionRecoveryError):
        transaction._validate_journal(tmp_path, workspace, data)
