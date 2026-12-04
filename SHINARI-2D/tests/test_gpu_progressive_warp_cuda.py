"""The Keys warped-template kernel of the GPU progressive carry-over on a real GPU (worker 0.14.0).

Run with SHINARI_TEST_CUDA=1 in the GPU worker's environment, which has CuPy
and OpenCV but neither SciPy nor PySide6 (pytest --noconftest). The kernel
(progressive_carryover_backend.CudaTemplateWarp compiling
progressive_warp.keys_warp_kernel_source: Keys' cubic kernel, a = -0.75, in
float64 at positions that are not rounded) must give what its NumPy
reference gives (progressive_warp.kernel_templates;
tests/test_gpu_progressive_warp_keys.py fixes the reference to the formula),
bit for bit:

* the reference on the device: float64, its non-finite pixels set to the
  median of the finite ones;
* warped templates at every subset size (5, 9, 13, 17, 21, 25, 29, 33, 41)
  for small, rotated, stretched and sheared starts and quarter turns;
* a point whose footprint box holds a non-finite pixel (every pixel NaN,
  0x7fc00000), and a point with a non-finite pixel one pixel outside its box
  (a finite template, the same whatever value that pixel holds: the Keys
  taps never leave the box);
* a quarter turn whose leftmost tap reads the edge column of its box;
* the refusal of malformed arguments and of use after close;
* the session's stages of one image from 33 down to 13 on the GPU: the
  templates cut from a point's first template and those made again at a
  smaller size equal the reference made at each size, points outside the
  image keep their plain template, and the installed statistics are those
  of the warped templates.

The unused quintic B-spline kernel
(progressive_warp.bspline5_warp_kernel_source) stays in the worker; no
session compiles it, so it has no CUDA tests.

Without SHINARI_TEST_CUDA=1 every test is skipped.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

from src.gpu_worker.shinari_gpu_zncc import progressive_carryover_backend as pcb
from src.gpu_worker.shinari_gpu_zncc import progressive_warp as pw

pytestmark = pytest.mark.skipif(os.environ.get("SHINARI_TEST_CUDA") != "1",
                                reason="explicit real CUDA run required")

SIZES = (5, 9, 13, 17, 21, 25, 29, 33, 41)
HEIGHT, WIDTH = 160, 192
NAN_BITS = 0x7fc00000


def _reference(rng, shape=(HEIGHT, WIDTH)):
    """A smooth float32 speckle image (a box blur keeps this file free of SciPy and OpenCV)."""
    noise = rng.uniform(0.0, 255.0, (shape[0] + 4, shape[1] + 4))
    smooth = sum(noise[i:i + shape[0], j:j + shape[1]] for i in range(5) for j in range(5)) / 25.0
    scaled = (smooth - smooth.min()) / (smooth.max() - smooth.min()) * 240.0 + 6.0
    return scaled.astype(np.float32)


def _rotation(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return (c - 1.0, -s, s, c - 1.0)


def _starts(rng, count):
    """A^-1 of small, rotated, stretched and sheared starts and quarter turns (all of them warp)."""
    rows = {
        "small": [tuple(row) for row in rng.normal(0.0, 0.02, (count, 4))],
        "rotation": ([_rotation(float(angle)) for angle in rng.uniform(-180.0, 180.0, count)]
                     + [_rotation(angle) for angle in (5.0, 15.0, 25.0, 35.0)]),
        "stretch": [],
        "shear": [],
        "quarter": [_rotation(90.0), _rotation(-90.0), (-1.0, -1.0, 1.0, -1.0)],
    }
    for sx, sy, angle in zip(rng.uniform(0.6, 1.6, count), rng.uniform(0.6, 1.6, count),
                             rng.uniform(-0.9, 0.9, count)):
        c, s = math.cos(angle), math.sin(angle)
        rows["stretch"].append((sx * c - 1.0, -sy * s, sx * s, sy * c - 1.0))
    for g in rng.uniform(-0.8, 0.8, count):
        rows["shear"] += [(0.0, float(g), 0.0, 0.0), (0.0, 0.0, float(g), 0.0)]
    result = {}
    for kind, values in rows.items():
        inverses, warp = pw.warp_inverses(np.asarray(values, dtype=np.float64))
        assert warp.all(), kind
        result[kind] = inverses
    return result


def _same_bits(got, want):
    host = got.get() if hasattr(got, "get") else np.asarray(got)
    return host.dtype == want.dtype and host.shape == want.shape and host.tobytes() == want.tobytes()


def _filled(reference):
    """The float64 reference with its non-finite pixels set to the median of the finite ones."""
    image = np.asarray(reference, dtype=np.float32).astype(np.float64)
    finite = np.isfinite(image)
    if not finite.all():
        image[~finite] = float(np.median(image[finite])) if finite.any() else 0.0
    return image


@pytest.mark.parametrize("case", ["finite", "nonfinite", "small", "all_nonfinite"])
def test_the_device_image_is_the_filled_float64_reference_bit_for_bit(case):
    import cupy as cp
    rng = np.random.default_rng(20261340)
    reference = _reference(rng, (7, 9) if case == "small" else (HEIGHT, WIDTH))
    if case == "nonfinite":
        reference[rng.integers(0, HEIGHT, 25), rng.integers(0, WIDTH, 25)] = np.nan
        reference[3, 4], reference[5, 6] = np.inf, -np.inf
        reference[0:4, 0:60] = 250.0   # the median and the mean of the finite pixels differ
    if case == "small":
        reference[3, 4] = np.nan
    if case == "all_nonfinite":
        reference[...] = np.nan
    prepared = pw.prepare_keys_reference(reference)
    assert prepared.image.tobytes() == _filled(reference).tobytes()
    warp = pcb.CudaTemplateWarp(reference)
    try:
        assert isinstance(warp.image, cp.ndarray) and warp.image.dtype == cp.float64
        assert warp.image.flags.c_contiguous and tuple(warp.image.shape) == reference.shape
        assert _same_bits(warp.image, prepared.image)
        assert np.array_equal(warp.table, prepared.nonfinite_table)
        assert warp.has_nonfinite == (case != "finite")
        assert warp.shape == reference.shape
        assert not hasattr(warp, "coefficients")
    finally:
        warp.close()
    assert warp.closed and warp.image is None and warp.kernel is None


@pytest.mark.parametrize("size", SIZES)
def test_kernel_templates_are_the_numpy_reference_bit_for_bit(size):
    rng = np.random.default_rng(20261341 + size)
    shape = (224, 256)
    reference = _reference(rng, shape)
    # The non-finite pixels lie left of x = 70. Every start here reaches at
    # most 47.2 px at 41 px (a stretch by 0.6), so every box of the image
    # centre (128, 112) lies in [78, 179] x [62, 163] and holds none, while
    # the box of (60, 60) always holds the infinite pixel and lies inside.
    reference[rng.integers(0, shape[0], 12), rng.integers(0, 70, 12)] = np.nan
    reference[60, 60] = np.inf
    prepared = pw.prepare_keys_reference(reference)
    starts = _starts(rng, 12)
    warp = pcb.CudaTemplateWarp(reference)
    try:
        finite_points, nan_points = {}, {}
        for kind, population in starts.items():
            k = 160
            centres = np.column_stack((rng.integers(0, shape[1], k),
                                       rng.integers(0, shape[0], k))).astype(np.int64)
            centres[0] = (60, 60)     # inside for every start, its box holds the infinite pixel
            centres[1] = (128, 112)   # inside for every start, its box holds no non-finite pixel
            inverses = population[rng.integers(0, len(population), k)]
            inside, boxes = pw.warp_footprints(centres, size, inverses, reference.shape)
            assert inside[0] and inside[1], (size, kind)
            bad = pw.boxes_hold_nonfinite(prepared.nonfinite_table, boxes[inside])
            assert bad[0] and not bad[1], (size, kind)
            got, kernel_ms = warp.templates(centres[inside], size, inverses[inside], bad)
            want = pw.kernel_templates(prepared, centres[inside], size, inverses[inside], bad)
            assert _same_bits(got, want), (size, kind)
            assert kernel_ms >= 0.0
            host = got.get()
            assert (host[bad].view(np.uint32) == NAN_BITS).all()
            assert np.isfinite(host[~bad]).all()
            finite_points[kind] = int((~bad).sum())
            nan_points[kind] = int(bad.sum())
        assert all(count > 0 for count in finite_points.values()), (size, finite_points)
        assert all(count > 0 for count in nan_points.values()), (size, nan_points)
        # An empty batch launches nothing.
        empty, empty_ms = warp.templates(np.zeros((0, 2), np.int64), size, np.zeros((0, 2, 2)),
                                         np.zeros(0, bool))
        assert empty.shape == (0, size, size) and empty_ms == 0.0
    finally:
        warp.close()


def _template_on_gpu(image, centre, size, inverse, boxes):
    """The kernel's template of one point of ``image``, its NaN flag and the NumPy reference."""
    warp = pcb.CudaTemplateWarp(image)
    try:
        bad = pw.boxes_hold_nonfinite(warp.table, boxes)
        got, _ms = warp.templates(centre, size, inverse, bad)
        host = got.get()
    finally:
        warp.close()
    want = pw.kernel_templates(pw.prepare_keys_reference(image), centre, size, inverse, bad)
    return host, bool(bad[0]), want


def test_a_nonfinite_pixel_in_the_box_gives_nan_and_one_just_outside_changes_nothing():
    rng = np.random.default_rng(20261342)
    base = _reference(rng)
    centre = np.asarray([[60, 60]], dtype=np.int64)
    inverse = np.asarray([pw.template_warp_inverse(_rotation(25.0))], dtype=np.float64)
    for size in (33, 25, 13):
        inside, boxes = pw.warp_footprints(centre, size, inverse, base.shape)
        assert inside[0]
        x0, y0, x1, y1 = (int(v) for v in boxes[0])
        mid_x, mid_y = (x0 + x1) // 2, (y0 + y1) // 2
        # In the box (a corner and two edges): NaN in every pixel.
        for (row, col), value in zip(((y0, x0), (mid_y, x1), (y1, mid_x)), (np.nan, np.inf, -np.inf)):
            image = base.copy()
            image[row, col] = value
            host, bad, want = _template_on_gpu(image, centre, size, inverse, boxes)
            assert bad and (host.view(np.uint32) == NAN_BITS).all(), (size, row, col)
            assert host.tobytes() == want.tobytes()
        # One pixel beyond each side of the box: finite, and the same whatever that pixel holds.
        for row, col in ((mid_y, x0 - 1), (mid_y, x1 + 1), (y0 - 1, mid_x), (y1 + 1, mid_x)):
            seen = set()
            for value in (np.nan, 0.0, 255.0, 1.0e6):
                image = base.copy()
                image[row, col] = value
                host, bad, want = _template_on_gpu(image, centre, size, inverse, boxes)
                assert not bad and np.isfinite(host).all(), (size, row, col, value)
                assert host.tobytes() == want.tobytes(), (size, row, col, value)
                seen.add(host.tobytes())
            assert len(seen) == 1, (size, row, col)


def test_a_quarter_turn_reads_the_edge_column_of_its_box():
    """A^-1 = ((2^-53, 1), (-1, 2^-53)) at 21 px around x = 20: the corner position
    rounds to 9.999999999999998, so its leftmost tap is column 8, the box's edge."""
    rng = np.random.default_rng(20261343)
    reference = _reference(rng)
    inverse = np.asarray([pw.template_warp_inverse(_rotation(90.0))], dtype=np.float64)
    assert inverse[0, 0, 0] == 2.0 ** -53 and inverse[0, 0, 1] == 1.0
    centre = np.asarray([[20, 48]], dtype=np.int64)
    inside, boxes = pw.warp_footprints(centre, 21, inverse, reference.shape)
    assert inside[0] and boxes[0, 0] == 8
    x, _y = pw.bspline5_template_coordinates(centre, 21, inverse)
    assert x.min() < 10.0 and np.floor(x).min() == 9.0
    assert np.floor(x).min() - 1 == boxes[0, 0]   # the leftmost tap is the box's edge column
    warp = pcb.CudaTemplateWarp(reference)
    try:
        got, _ms = warp.templates(centre, 21, inverse, np.zeros(1, dtype=bool))
        want = pw.kernel_templates(pw.prepare_keys_reference(reference), centre, 21, inverse,
                                   np.zeros(1, dtype=bool))
        assert _same_bits(got, want) and np.isfinite(want).all()
    finally:
        warp.close()


def test_kernel_refuses_malformed_arguments_and_use_after_close():
    rng = np.random.default_rng(20261344)
    warp = pcb.CudaTemplateWarp(_reference(rng))
    inverses = np.asarray([pw.template_warp_inverse(_rotation(10.0))], dtype=np.float64)
    centre = np.asarray([[60, 60]], dtype=np.int64)
    flags = np.zeros(1, dtype=bool)
    try:
        for arguments in ((centre, 8, inverses, flags), (centre.astype(np.float64), 9, inverses, flags),
                          (centre, 9, inverses.astype(np.float32), flags),
                          (centre, 9, inverses, flags.astype(np.uint8)), (centre, 9, inverses, flags[:0])):
            with pytest.raises(ValueError):
                warp.templates(*arguments)
    finally:
        warp.close()
    with pytest.raises(RuntimeError, match="closed"):
        warp.templates(centre, 9, inverses, flags)
    with pytest.raises(ValueError, match="float32"):
        pcb.CudaTemplateWarp(_reference(rng).astype(np.float64))


# ------------------------------------------------------------------ the session's stages

STAGE_SEQUENCE = (33, 29, 25, 21, 17, 13)
STAGE_RADII = (4, 8, 10)


def _cuda_session(reference, centers, ss=13, search=10):
    """A combined session on CUDA with the real stage matchers and template kernel.

    The parent's own parts (its target-size search, store and IC-GN) are not
    made: these tests use the stages only.
    """
    from src.gpu_worker.shinari_gpu_zncc import icgn_reference as ir
    from src.gpu_worker.shinari_gpu_zncc import stateful_protocol as protocol
    from src.gpu_worker.shinari_gpu_zncc.contracts import ZNCCGeometry
    from src.gpu_worker.shinari_gpu_zncc.fused_backend import FusedZNCCOptions
    from src.gpu_worker.shinari_gpu_zncc.progressive_backend import normalize_progressive_config

    n = len(centers)
    half = ss // 2
    cx, cy = centers[:, 0].astype(np.int64), centers[:, 1].astype(np.int64)
    fits = (cx - half >= 0) & (cy - half >= 0) & (cx + half < WIDTH) & (cy + half < HEIGHT)
    arrays = {key: np.zeros(shape, dtype=dtype)
              for key, (dtype, shape) in protocol.array_specs(n, ss, 6).items()}
    offsets = np.arange(-half, half + 1)
    arrays["templates"][fits] = reference[cy[fits][:, None, None] + offsets[None, :, None],
                                          cx[fits][:, None, None] + offsets[None, None, :]]
    arrays.update(template_valid=fits.astype(np.uint8), reference_centers=centers.copy(),
                  search_centers=centers.copy(), point_ids=np.arange(n, dtype=np.int64))
    arrays["active"][:] = 1
    s = pcb.ProgressiveCarryoverSession.__new__(pcb.ProgressiveCarryoverSession)
    s.metadata = protocol.validate_metadata(dict(
        schema_version=1, session_id="cuda-stages", signature="0" * 64, frame_index=0,
        state_epoch=0, mode="carryover", global_motion_comp=False, icgn_fallback="nan"), "init")
    s.mode, s.n, s.ss, s.method = "carryover", n, ss, "icgn"
    s.settings = ir.ICGNSettings(interpolation="bspline5", seed_retry=False)
    s.state = protocol.freeze_arrays(protocol.validate_state_arrays(arrays, n, ss, 6))
    s.geometry = ZNCCGeometry(ss, search)
    s.image_shape = tuple(reference.shape)
    s.device_index = 0
    s.phase, s.failed, s.closed = "ready", False, False
    s.matcher = s.refiner = s.store = None
    s.last_algorithm, s._nonfinite_operations = "", []
    config = normalize_progressive_config(
        {"subset_sequence": list(STAGE_SEQUENCE), "refine_search_radii": list(STAGE_RADII)},
        ss, search)
    try:
        s._initialize_progressive(reference, centers, config, FusedZNCCOptions())
    except BaseException:
        s.close()
        raise
    return s


def test_cuda_session_stages_cut_and_make_the_reference_templates():
    import cupy as cp
    rng = np.random.default_rng(20261345)
    reference = _reference(rng)
    reference[70:91, 86:107] = 255.0    # a flat plain template at the smaller sizes
    reference[60, 140] = np.nan         # inside 25 degree boxes at 33 and 29 px only
    lines_x = np.array([17.0, 22.0, 27.0, 60.0, 96.0, 120.0, 160.0, 170.0, 175.0])
    lines_y = np.array([17.0, 22.0, 60.0, 80.0, 120.0, 138.0, 143.0])
    centers = np.array([(x, y) for y in lines_y for x in lines_x])
    big = _rotation(25.0)
    choices = [big, big, _rotation(6.0), (0.02, -0.01, 0.015, 0.01), (0.0, 0.0, 0.0, 0.0)]
    gradients = np.array([choices[int(k)] for k in rng.integers(0, len(choices), len(centers))])
    nan_point = int(np.flatnonzero((centers == (120.0, 60.0)).all(axis=1))[0])
    gradients[nan_point] = big
    inverses, warp = pw.warp_inverses(gradients)
    prepared = pw.prepare_keys_reference(reference)
    session = _cuda_session(reference, centers)
    try:
        assert isinstance(session._warp, pcb.CudaTemplateWarp) and session._warp.has_nonfinite
        assert session._progressive_record_base()["template_source"] == "cuda-keys-f64"
        # A host array is not the session's device array.
        size = STAGE_SEQUENCE[0]
        ids = np.flatnonzero(session._stage_fits[size])[:1]
        with pytest.raises(ValueError, match="on the session's device"):
            session._install_stage_templates(size, ids, np.zeros((1, size, size), np.float32))
        pending = np.ones(len(centers), dtype=bool)
        totals = dict(cropped=0, made=0, nonfinite=0, outside=0)
        for size in STAGE_SEQUENCE:
            stage = {}
            flat = session._stage_templates(size, pending, inverses, warp, stage)
            installed, raw = session._frame_templates[size]
            mask = warp & session._stage_fits[size] & session._stage_texture[size]
            direct = pw.keys_warp_templates(prepared, session.grid, size, inverses, mask)
            expected = np.flatnonzero(direct.applied & ~direct.flat)
            assert np.array_equal(installed, expected), size
            assert isinstance(raw, cp.ndarray) and _same_bits(raw, direct.templates[expected]), size
            assert np.array_equal(flat, direct.applied & direct.flat), size
            assert stage["warp_outside_count"] == direct.outside_count
            assert stage["warp_nonfinite_count"] == int(np.count_nonzero(direct.nonfinite))
            assert stage["warp_kernel_count"] + stage["warp_cropped_count"] == direct.applied_count
            # The matchers hold, at the installed rows, the statistics of the
            # reference templates made on the device by the same function, and
            # the plain ones elsewhere (points outside the image included).
            rows = session._stage_positions[size]
            plain = session._stage_plain[size]
            statistics = pcb.template_statistics(cp, cp.asarray(direct.templates[expected]))
            others = np.setdiff1d(np.arange(len(plain["templates"])), rows[expected])
            for key in session._stage_keys[size]:
                matcher = session.stage_matchers[key]
                for name in pcb.STAGE_TEMPLATE_KEYS:
                    values = getattr(matcher, name).get()
                    assert values[rows[expected]].tobytes() == statistics[name].get().tobytes()
                    assert values[others].tobytes() == plain[name][others].get().tobytes()
            session._restore_stage_templates(size)
            for key in session._stage_keys[size]:
                for name in pcb.STAGE_TEMPLATE_KEYS:
                    assert getattr(session.stage_matchers[key], name) is plain[name]
            totals["cropped"] += stage["warp_cropped_count"]
            totals["made"] += stage["warp_kernel_count"]
            totals["nonfinite"] += stage["warp_nonfinite_count"]
            totals["outside"] += stage["warp_outside_count"]
        assert all(value > 0 for value in totals.values()), totals
        session._release_template_cache()
        assert not session._crop_sources
    finally:
        session.close()
    assert session.closed and session._warp is None
