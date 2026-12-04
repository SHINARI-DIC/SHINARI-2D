"""The GPU worker's post-processing and the engine's array hand-off must
reproduce the product CPU engine bit for bit.

These tests run on the CPU only. The worker's OpenCV CPU matcher produces the
same five-point correlation scores as the product engine, so the worker's
axis-independent subpixel refinement and its matched-centre arithmetic must
reproduce the engine's stored float32 values exactly. The engine's array
hand-off (``match_rows``) must store exactly what the per-tuple loop stores.
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters, OpenCVBackend
from src.gpu_worker.shinari_gpu_zncc.adapter import (
    ShinariZNCCAdapter,
    ZNCCIntegrationMode,
)
from src.gpu_worker.shinari_gpu_zncc.contracts import (
    CompactZNCCResult,
    ZNCCGeometry,
)
from src.gpu_worker.shinari_gpu_zncc.reference import (
    matched_centers_from_compact,
    observable_axes,
    subpixel_offsets_from_cross,
)


RESULT_FIELDS = (
    "displacements", "correlation", "grid_x", "grid_y",
    "exx", "eyy", "exy", "inplane_jacobian",
)


def _speckle(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = cv2.GaussianBlur(rng.normal(115.0, 34.0, (size, size)), (0, 0), 0.8)
    return np.clip(np.rint(raw), 0, 255).astype(np.uint8)


def _shift(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    return cv2.warpAffine(
        image,
        np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]]),
        image.shape[::-1],
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )


def _params(subset: int, search: int, method: str) -> DICParameters:
    return DICParameters(
        method="TplMatch",
        subset_size=subset,
        step_size=8,
        search_range=search,
        update_reference=False,
        global_motion_comp=False,
        adaptive_reference=False,
        subpixel_method=method,
        n_workers=1,
        use_gpu=False,
    )


def _assert_bit_identical(left, right) -> None:
    for name in RESULT_FIELDS:
        a = np.asarray(getattr(left, name))
        b = np.asarray(getattr(right, name))
        assert a.shape == b.shape and a.dtype == b.dtype, name
        np.testing.assert_array_equal(
            np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8), err_msg=name
        )


class _AdapterRowsProvider:
    """Bridge the worker's CPU adapter into the engine through match_rows."""

    def __init__(self, subset: int, search: int) -> None:
        self.subset = subset
        self.search = search
        self.adapter = None

    def initialize(self, reference_image, subset_centers, params) -> None:
        self.adapter = ShinariZNCCAdapter(
            reference_image,
            subset_centers,
            subset_size=self.subset,
            search_range=self.search,
            mode=ZNCCIntegrationMode(),
            backend="cpu",
            cpu_workers=1,
        )

    def _matrix(self, current, method: str) -> np.ndarray:
        assert self.adapter is not None
        frame = self.adapter.process_frame(current, subpixel_method=method)
        assert bool(np.all(frame.valid)), "fixture must keep every subset valid"
        rows = np.empty((frame.valid.size, 6), dtype=np.float64)
        rows[:, 0] = np.arange(frame.valid.size)
        rows[:, 1] = frame.u
        rows[:, 2] = frame.v
        rows[:, 3] = frame.center_x
        rows[:, 4] = frame.center_y
        rows[:, 5] = frame.correlation
        return rows

    def match_rows(self, current, *, subpixel_method):
        return self._matrix(current, subpixel_method)

    def match(self, current, *, subpixel_method):
        return (
            (int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]))
            for r in self._matrix(current, subpixel_method)
        )

    def close(self) -> None:
        if self.adapter is not None:
            self.adapter.close()


class _AdapterTupleProvider(_AdapterRowsProvider):
    """The same bridge without match_rows, forcing the per-tuple loop."""

    match_rows = None  # type: ignore[assignment]


def _run_engine(params, reference, current, roi, provider=None):
    engine = DICEngine(params, zncc_provider=provider)
    try:
        engine.set_reference_image(reference, roi)
        return engine.process_frame(current)
    finally:
        engine.close()


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_axis_independent_offsets_match_cpu_rule(method: str) -> None:
    """Every peak position and score pattern must give the CPU's offsets."""
    rng = np.random.default_rng(2026)
    geometry = ZNCCGeometry(9, 3)
    edge = geometry.response_size - 1
    positions = [0, 1, 3, edge - 1, edge]
    rows: list[tuple[int, int, np.ndarray]] = []
    for px, py in itertools.product(positions, positions):
        for sample in range(48):
            if sample % 3 == 0:
                cross = rng.uniform(0.05, 1.0, 5)
            elif sample % 3 == 1:
                cross = rng.uniform(-0.3, 1.0, 5)
            else:
                cross = rng.uniform(0.6, 0.7, 5)
                if sample % 6 == 2:
                    cross[1] = cross[2] = cross[0]  # flat denominator
            # Repeat the boundary value in the missing direction as the
            # worker contract specifies; it must never be used.
            if px == 0:
                cross[1] = cross[0]
            if px == edge:
                cross[2] = cross[0]
            if py == 0:
                cross[3] = cross[0]
            if py == edge:
                cross[4] = cross[0]
            rows.append((px, py, cross.astype(np.float32)))
    peak_x = np.asarray([r[0] for r in rows], dtype=np.int32)
    peak_y = np.asarray([r[1] for r in rows], dtype=np.int32)
    cross = np.stack([r[2] for r in rows])
    compact = CompactZNCCResult(
        peak_x=peak_x,
        peak_y=peak_y,
        score=cross[:, 0].copy(),
        cross=cross,
        valid=np.ones(len(rows), dtype=bool),
        actual_device="test",
        chunk_size=1,
        kernel_ms=0.0,
    )
    dx, dy = subpixel_offsets_from_cross(compact, geometry, method)
    x_obs, y_obs = observable_axes(compact, geometry)
    for k, (px, py, values) in enumerate(rows):
        response = np.full(
            (geometry.response_size, geometry.response_size), -5.0, np.float32
        )
        response[py, px] = values[0]
        if px > 0:
            response[py, px - 1] = values[1]
        if px < edge:
            response[py, px + 1] = values[2]
        if py > 0:
            response[py - 1, px] = values[3]
        if py < edge:
            response[py + 1, px] = values[4]
        expected = OpenCVBackend._subpixel_offset(response, px, py, method)
        assert (dx[k], dy[k]) == expected, (k, px, py, values.tolist())
        assert x_obs[k] == (0 < px < edge)
        assert y_obs[k] == (0 < py < edge)


def test_boundary_mask_matches_scalar_check() -> None:
    rng = np.random.default_rng(7)
    half, ss, sr, H, W = 8, 17, 12, 96, 128
    n = 4000
    cx = rng.integers(half, W - half, n).astype(np.float64)
    cy = rng.integers(half, H - half, n).astype(np.float64)
    # Matched centres near, exactly on, and off the response limits.
    offsets = rng.choice(
        [-sr, -sr + 1e-7, -sr + 0.5, 0.0, 0.37, sr - 0.5, sr - 1e-7, sr],
        size=(n, 2),
    )
    mx = cx + offsets[:, 0]
    my = cy + offsets[:, 1]
    expected = np.asarray([
        OpenCVBackend._match_center_on_search_boundary(
            float(cx[i]), float(cy[i]), float(mx[i]), float(my[i]),
            half, ss, sr, H, W,
        )
        for i in range(n)
    ])
    actual = OpenCVBackend._match_centers_on_search_boundary(
        cx, cy, mx, my, half, ss, sr, H, W
    )
    np.testing.assert_array_equal(actual, expected)
    assert expected.any() and not expected.all()


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
@pytest.mark.parametrize("subset,search", [(21, 12), (17, 50)])
def test_cpu_worker_through_engine_reproduces_product_cpu_bits(
    method: str, subset: int, search: int
) -> None:
    """Worker CPU scores + worker refinement + engine array hand-off == CPU engine.

    The full-image region of interest places subsets at every image edge, so
    rows with one observable axis, both, and clipped responses all occur.
    """
    size = 200
    reference = _speckle(size, 11)
    current = _shift(reference, 0.51, -0.47)
    roi = (0, 0, size, size)
    params = _params(subset, search, method)
    cpu = _run_engine(params, reference, current, roi)
    via_rows = _run_engine(
        params, reference, current, roi, _AdapterRowsProvider(subset, search)
    )
    via_tuples = _run_engine(
        params, reference, current, roi, _AdapterTupleProvider(subset, search)
    )
    assert np.isfinite(cpu.displacements).any()
    _assert_bit_identical(cpu, via_rows)
    _assert_bit_identical(cpu, via_tuples)


def test_matched_centers_use_supplied_fractional_centers() -> None:
    """A fractional centre is re-based like the CPU: tpx + (cx_f - tx)."""
    geometry = ZNCCGeometry(9, 3)
    cross = np.asarray([[0.9, 0.7, 0.8, 0.75, 0.85]], dtype=np.float32)
    compact = CompactZNCCResult(
        peak_x=np.asarray([4], dtype=np.int32),
        peak_y=np.asarray([2], dtype=np.int32),
        score=cross[:, 0].copy(),
        cross=cross,
        valid=np.asarray([True]),
        actual_device="test",
        chunk_size=1,
        kernel_ms=0.0,
    )
    centers = np.asarray([[40.3, 51.6]])
    dx, dy = subpixel_offsets_from_cross(compact, geometry, "parabola")
    center_x, center_y, u, v = matched_centers_from_compact(
        compact, geometry, "parabola", centers
    )
    tx, ty = 40, 52
    found_x = (tx - 4 - 3) + (4 + dx[0]) + 4
    found_y = (ty - 4 - 3) + (2 + dy[0]) + 4
    assert center_x[0] == 40.3 + (found_x - tx)
    assert center_y[0] == 51.6 + (found_y - ty)
    assert u[0] == center_x[0] - 40.3 and v[0] == center_y[0] - 51.6


def test_array_hand_off_rejects_malformed_rows_like_the_tuple_loop() -> None:
    n = 3
    poi0 = np.asarray([[20, 20], [40, 20], [60, 20]], dtype=np.float32)
    good = np.column_stack([
        np.arange(n), np.zeros(n), np.zeros(n), poi0[:, 0], poi0[:, 1],
        np.ones(n),
    ]).astype(np.float64)

    def store(rows):
        displacements = np.full((n, 2), np.nan, dtype=np.float32)
        scores = np.full(n, np.nan, dtype=np.float32)
        new_poi = poi0.copy()
        OpenCVBackend._store_provider_rows(
            rows, n, poi0, displacements, new_poi, scores, 8, 17, 12, 96, 128
        )
        return displacements, new_poi, scores

    displacements, new_poi, scores = store(good)
    assert np.all(displacements == 0.0) and np.all(scores == 1.0)
    np.testing.assert_array_equal(new_poi, poi0)
    with pytest.raises(RuntimeError):
        store(good[:, :5])
    with pytest.raises(RuntimeError):
        store(good[:2])
    reordered = good[[1, 0, 2]]
    with pytest.raises(RuntimeError):
        store(reordered)
    bad = good.copy()
    bad[1, 5] = np.nan
    with pytest.raises(RuntimeError):
        store(bad)
    with pytest.raises(RuntimeError):
        store(np.asarray([[0, "x", 0, 0, 0, 0]] * n, dtype=object))


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
@pytest.mark.parametrize("subset,search", [(21, 12), (17, 50)])
def test_cpu_worker_edge_rows_are_refit_and_match_cpu_bits(method, subset, search):
    size = 200
    reference = _speckle(size, 11)
    current = _shift(reference, 0.30, 0.20)
    roi = (0, 0, size, size)
    params = _params(subset, search, method)
    cpu = _run_engine(params, reference, current, roi)
    via_rows = _run_engine(
        params, reference, current, roi, _AdapterRowsProvider(subset, search))
    via_tuples = _run_engine(
        params, reference, current, roi, _AdapterTupleProvider(subset, search))
    assert np.isfinite(cpu.displacements).any()
    _assert_bit_identical(cpu, via_rows)
    _assert_bit_identical(cpu, via_tuples)
    assert float(np.mean(cpu.u[1:-1, 0])) > 0.05


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_edge_helper_mixed_dtypes_cast_only_the_cutout(method, monkeypatch):
    from src.gpu_worker.shinari_gpu_zncc.reference import image_edge_axis_offset

    reference = _speckle(200, 11)
    current = _shift(reference, 0.30, 0.20)
    tmpl_u8 = reference[30:51, :21].copy()
    tmpl_f32 = tmpl_u8.astype(np.float32)
    current_before = current.tobytes()
    template_before = tmpl_f32.tobytes()
    expected = image_edge_axis_offset(
        current.astype(np.float32), tmpl_f32, 0, 30, 0, -1, method)
    assert np.isfinite(expected) and abs(expected) > 0.05
    original_match = cv2.matchTemplate
    calls = []

    def recorded_match(strip, sub, mode):
        calls.append((strip.shape, sub.shape, strip.dtype, sub.dtype))
        return original_match(strip, sub, mode)

    monkeypatch.setattr(cv2, "matchTemplate", recorded_match)
    for helper in (image_edge_axis_offset, OpenCVBackend._image_edge_axis_offset):
        calls.clear()
        actual = helper(current, tmpl_f32, 0, 30, 0, -1, method)
        assert actual == expected
        assert calls == [((21, 22), (21, 20), np.dtype("float32"), np.dtype("float32"))]
        calls.clear()
        same_type = helper(current, tmpl_u8, 0, 30, 0, -1, method)
        assert np.isfinite(same_type)
        assert calls == [((21, 22), (21, 20), np.dtype("uint8"), np.dtype("uint8"))]
    assert current.tobytes() == current_before
    assert tmpl_f32.tobytes() == template_before


@pytest.mark.parametrize("method", ["parabola", "gaussian"])
def test_adapter_refits_uint8_current_with_float32_reference_fallback(method, monkeypatch):
    # Reproduce CUDA host-side storage using an actual CPU float32 matcher.
    # This does not test or qualify a CUDA kernel.
    from src.gpu_worker.shinari_gpu_zncc import adapter as adapter_module
    from src.gpu_worker.shinari_gpu_zncc.cpu_backend import OpenCVCPUZNCCMatcher

    reference = _speckle(200, 11)
    current = _shift(reference, 0.30, 0.20)
    centers = np.asarray([[10.0, 40.0], [80.0, 80.0], [189.0, 140.0]])
    received_dtypes = []
    refined_axes = []

    class Float32StoredMatcher:
        def __init__(self, supplied, supplied_centers, geometry, *, options=None):
            assert supplied.dtype == np.uint8
            assert options is None or not options.verify_ambiguous_with_opencv
            self.delegate = OpenCVCPUZNCCMatcher(
                supplied.astype(np.float32), supplied_centers, geometry, n_workers=1)
            self.reference_cpu = None
            self.reference = self.delegate.reference

        def match(self, frame):
            received_dtypes.append(frame.dtype)
            assert frame.dtype == np.uint8
            return self.delegate.match(frame.astype(np.float32))

        def close(self):
            self.delegate.close()

    original_refine = adapter_module.refine_image_edge_axes

    def record_refine(*args):
        count = original_refine(*args)
        refined_axes.append(count)
        return count

    with ShinariZNCCAdapter(
        reference.astype(np.float32), centers, subset_size=21, search_range=12,
        mode=ZNCCIntegrationMode(), backend="cpu", cpu_workers=1,
    ) as control:
        expected = control.process_frame(current.astype(np.float32), subpixel_method=method)
    monkeypatch.setattr(adapter_module, "CupyFusedZNCCMatcher", Float32StoredMatcher)
    monkeypatch.setattr(adapter_module, "refine_image_edge_axes", record_refine)
    with ShinariZNCCAdapter(
        reference, centers, subset_size=21, search_range=12,
        mode=ZNCCIntegrationMode(), backend="cuda",
    ) as adapter:
        assert adapter.matcher.reference_cpu is None
        assert adapter.matcher.reference.dtype == np.float32
        actual = adapter.process_frame(current, subpixel_method=method)
    assert received_dtypes == [np.dtype("uint8")]
    assert len(refined_axes) == 1 and refined_axes[0] > 0
    assert np.all(actual.valid)
    assert actual.u[0] > 0.05
    for name in ("u", "v", "center_x", "center_y", "correlation", "valid"):
        np.testing.assert_array_equal(
            np.ascontiguousarray(getattr(actual, name)).view(np.uint8),
            np.ascontiguousarray(getattr(expected, name)).view(np.uint8), err_msg=name)
    for name in ("peak_x", "peak_y", "score", "cross", "valid", "response_bounds"):
        np.testing.assert_array_equal(
            getattr(actual.compact, name), getattr(expected.compact, name), err_msg=name)
