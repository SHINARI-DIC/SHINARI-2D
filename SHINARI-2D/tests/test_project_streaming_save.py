"""Project-save field compatibility, write sizes, and injected failures."""

from dataclasses import replace
import io
import zipfile

import numpy as np
import pytest

import src.core.io_handler as io_handler
from src.core.dic_engine import DICResult
from src.core.io_handler import ProjectFile


def _results():
    frames = []
    for index, dtype in enumerate((np.float32, np.float64, np.float32)):
        # Displacement components are strided views; scalar fields include
        # Fortran-order arrays alongside arrays constructed from reversed views.
        value = np.arange(24, dtype=dtype).reshape(4, 6)[:, ::2] + index
        displacement = np.empty((4, 3, 2), dtype=dtype)
        displacement[..., 0] = value
        displacement[..., 1] = -value
        value[0, 0] = np.nan
        frame = DICResult(
            displacements=displacement,
            correlation=np.full((4, 3), 0.91, dtype=dtype),
            exx=np.asfortranarray(value * 1e-8),
            eyy=value[::-1] * -2e-8,
            exy=value[:, ::-1] * 3e-8,
            grid_x=value.copy(), grid_y=value.copy(),
            inplane_jacobian=None if index == 1 else value + 1,
            progressive_subset_size=np.full((4, 3), 100001, dtype=np.int64),
            strain_from_affine=True,
        )
        for offset, name in enumerate(ProjectFile.TFILTER_AFFINE_FLOAT32_FIELDS):
            setattr(frame, name, None if index == offset else value * 0.01)
        frames.append(frame)
    return frames


def _grid(frames):
    """The same frames as a temporal estimate, which always carries grid strain."""
    return [replace(frame, strain_from_affine=False) for frame in frames]


def test_save_does_not_call_numpy_stack(tmp_path, monkeypatch):
    frames = _results()

    def reject_stack(*args, **kwargs):
        raise AssertionError("save called np.stack")

    with monkeypatch.context() as patch:
        patch.setattr(np, "stack", reject_stack)
        path = ProjectFile.save(
            str(tmp_path / "日本語 space" / "stream.dicproj"), preset={},
            results=frames, tfilter_results=frames,
            temporal_integration_results=_grid(frames), strain_results=frames,
            reference_frame=np.arange(60, dtype=np.uint16).reshape(6, 10)[:, ::2],
        )
    restored = ProjectFile.load(str(path))
    assert len(restored.results) == len(frames)
    assert len(restored.tfilter_results) == len(frames)
    assert len(restored.temporal_integration_results) == len(frames)


def test_saved_numeric_fields_match_numpy_stack(tmp_path):
    frames = _results()
    reference = np.arange(60, dtype=np.uint16).reshape(6, 10)[:, ::2]
    path = ProjectFile.save(
        str(tmp_path / "all.dicproj"), preset={}, results=frames,
        tfilter_results=frames, temporal_integration_results=_grid(frames),
        strain_results=frames, reference_frame=reference,
    )
    with zipfile.ZipFile(path) as archive:
        with np.load(io.BytesIO(archive.read(ProjectFile.REFERENCE_NAME))) as data:
            np.testing.assert_array_equal(data["reference_frame"], reference)
        for member, names, dtype in (
            (ProjectFile.RESULTS_NAME,
             ("u", "v", "exx", "eyy", "exy", "correlation", "grid_x", "grid_y"), None),
            (ProjectFile.TFILTER_NAME,
             ProjectFile.TFILTER_BASE_FLOAT32_FIELDS, np.float32),
            (ProjectFile.TEMPORAL_INTEGRATION_NAME,
             ProjectFile.TFILTER_BASE_FLOAT32_FIELDS, np.float32),
            (ProjectFile.STRAIN_NAME,
             ("exx", "eyy", "exy", "inplane_jacobian"), np.float32),
        ):
            with np.load(io.BytesIO(archive.read(member))) as data:
                for name in names:
                    expected = np.stack([
                        getattr(frame, name) if getattr(frame, name) is not None
                        else np.full(frame.exx.shape, np.nan)
                        for frame in frames
                    ])
                    if dtype is not None:
                        expected = expected.astype(dtype)
                    assert data[name].dtype == expected.dtype
                    np.testing.assert_array_equal(data[name], expected)
                if member in (ProjectFile.RESULTS_NAME, ProjectFile.TFILTER_NAME):
                    for name in ProjectFile.TFILTER_AFFINE_FLOAT32_FIELDS:
                        expected = np.stack([
                            getattr(frame, name) if getattr(frame, name) is not None
                            else np.full(frame.exx.shape, np.nan)
                            for frame in frames
                        ])
                        if dtype is not None:
                            expected = expected.astype(dtype)
                        assert data[name].dtype == expected.dtype
                        np.testing.assert_array_equal(data[name], expected)
                    np.testing.assert_array_equal(
                        data["strain_from_affine"], [False, False, False],
                    )
                if member == ProjectFile.RESULTS_NAME:
                    assert data["progressive_subset_size"].dtype == np.uint32
                    assert np.all(data["progressive_subset_size"] == 100001)
                if member == ProjectFile.TEMPORAL_INTEGRATION_NAME:
                    np.testing.assert_array_equal(
                        data["inplane_jacobian_present"], [True, False, True],
                    )


@pytest.mark.parametrize("member", [
    ProjectFile.REFERENCE_NAME, ProjectFile.RESULTS_NAME,
    ProjectFile.TFILTER_NAME, ProjectFile.TEMPORAL_INTEGRATION_NAME,
    ProjectFile.STRAIN_NAME,
])
@pytest.mark.parametrize("failure", [OSError, MemoryError, KeyboardInterrupt])
def test_partial_stream_failure_preserves_original(tmp_path, monkeypatch,
                                                  member, failure):
    path = ProjectFile.save(str(tmp_path / "original.dicproj"), preset={"saved": 1})
    original = path.read_bytes()
    original_write = zipfile._ZipWriteFile.write
    matching_writes = 0

    def failing_write(stream, data):
        nonlocal matching_writes
        if stream._zinfo.filename == member:
            matching_writes += 1
            if matching_writes == 3:
                raise failure("simulated failure after partial member write")
        return original_write(stream, data)

    monkeypatch.setattr(zipfile._ZipWriteFile, "write", failing_write)
    frames = _results()
    with pytest.raises(failure, match="simulated failure"):
        ProjectFile.save(
            str(path), preset={"saved": 2}, results=frames,
            tfilter_results=frames, temporal_integration_results=_grid(frames),
            strain_results=frames, reference_frame=np.zeros((5, 5)),
        )
    assert matching_writes >= 3
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_replace_failure_preserves_original_and_cleans_temporary(tmp_path, monkeypatch):
    path = ProjectFile.save(str(tmp_path / "original.dicproj"), preset={"saved": 1})
    original = path.read_bytes()

    def fail_replace(source, destination):
        raise PermissionError("destination is locked")

    monkeypatch.setattr(io_handler.os, "replace", fail_replace)
    with pytest.raises(PermissionError, match="destination is locked"):
        ProjectFile.save(str(path), preset={"saved": 2}, results=_results())
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_large_broadcast_frame_uses_bounded_npy_writes(tmp_path, monkeypatch):
    # Broadcast arrays represent 24 MiB each while retaining one scalar, so the
    # test checks NPY write sizes without storing a dense input array.
    frame = _results()[0]
    for name in ("exx", "eyy", "exy", "grid_x", "grid_y", "correlation"):
        setattr(frame, name, np.broadcast_to(np.float64(0.125), (2048, 1536)))
    frame.displacements = np.broadcast_to(np.float64(0.25), (2048, 1536, 2))
    frame.inplane_jacobian = None
    frame.progressive_subset_size = None
    for name in ProjectFile.TFILTER_AFFINE_FLOAT32_FIELDS:
        setattr(frame, name, None)
    original_write = zipfile._ZipWriteFile.write
    largest_write = 0

    def bounded_write(stream, data):
        nonlocal largest_write
        if stream._zinfo.filename.endswith(".npy"):
            largest_write = max(largest_write, len(data))
            assert len(data) <= 1024 * 1024
        return original_write(stream, data)

    monkeypatch.setattr(zipfile._ZipWriteFile, "write", bounded_write)
    ProjectFile.save(str(tmp_path / "bounded.dicproj"), preset={}, results=[frame])
    assert largest_write == 1024 * 1024


@pytest.mark.parametrize("dtype", [">f4", ">f8", "<f4", "<f8"])
@pytest.mark.parametrize("count", [1, 3])
def test_explicit_byte_orders_match_numpy_stack(tmp_path, dtype, count):
    frames = _results()[:count]
    for frame in frames:
        frame.exx = frame.exx.astype(dtype)
    expected = np.stack([frame.exx for frame in frames])
    path = ProjectFile.save(str(tmp_path / "endian.dicproj"), preset={}, results=frames)
    with zipfile.ZipFile(path) as archive:
        with np.load(io.BytesIO(archive.read(ProjectFile.RESULTS_NAME))) as arrays:
            assert arrays["exx"].dtype == expected.dtype
            np.testing.assert_array_equal(arrays["exx"], expected)


def test_mixed_numeric_types_keep_all_frame_promotion(tmp_path):
    frames = _results()
    for frame, dtype in zip(frames, (np.int8, np.uint8, np.float16)):
        frame.exx = np.arange(12, dtype=dtype).reshape(4, 3)
    expected = np.stack([frame.exx for frame in frames])
    path = ProjectFile.save(str(tmp_path / "types.dicproj"), preset={}, results=frames)
    with zipfile.ZipFile(path) as archive:
        with np.load(io.BytesIO(archive.read(ProjectFile.RESULTS_NAME))) as arrays:
            assert arrays["exx"].dtype == expected.dtype == np.float16
            np.testing.assert_array_equal(arrays["exx"], expected)
