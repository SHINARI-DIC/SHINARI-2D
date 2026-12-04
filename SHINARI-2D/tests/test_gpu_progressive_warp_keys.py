r"""Keys' cubic warped templates of the GPU progressive carry-over (cuda-keys-f64), on the CPU only.

From 1.25.0 the GPU worker warps the reference templates of
the progressive chain with Keys' cubic kernel (a = -0.75, the weights of
OpenCV's INTER_CUBIC) in float64 at positions that are not rounded.
progressive_warp's Keys functions (keys_weights, prepare_keys_reference,
sample_keys_templates, kernel_templates, HostTemplateWarp,
keys_warp_templates) are the NumPy reference of that CUDA kernel, and
scripts/gpu_qualification/keys_template_warp.py makes the same templates on
the CPU for the runs that are compared with the GPU. These tests fix

* the reference to the documented formula, computed pixel by pixel in Python
  floats without calling it: templates at sizes 5 and 33 of small, rotated
  (25 degrees), stretched, sheared and quarter-turn starts, float32 bit for
  bit (with pixels at t = 0 exactly and at t close to 1);
* the weights: t = 0 gives (0, 1, 0, 0) and t = 0.25 gives (-0.10546875,
  0.87890625, 0.26171875, -0.03515625) exactly, and the linear function
  f(k) = k at the taps -1, 0, 1, 2 gives 0.296875 exactly, also through a
  template of a ramp image;
* the direction against the product's CPU template
  (progressive_dic.warped_reference_template, cv2.warpAffine INTER_CUBIC):
  at most 2e-3 apart where every position is a multiple of 1/32 px, bit for
  bit at the integer positions of exact quarter and half turns; the largest
  and the RMS difference at general starts are recorded, not judged;
* non-finite pixels: a footprint box that holds one gives NaN (0x7fc00000)
  in every pixel; one just outside the box gives a finite template that is
  the same whatever value that pixel has (the Keys taps never leave the box);
* the footprint test of many points at once (warp_footprints) to the
  product's warped_reference_template, inside exactly where it returns a
  template, for random gradients, rotations beyond 35 degrees, stretches,
  shears, the four image edges and every subset size; every tap of a point
  inside to its footprint box; the non-finite table to a direct look at
  every box; the float64 image to the median-filled reference;
* the centre crop of a larger template to the template made at each smaller
  size, bit for bit; a constant region to an exactly constant, flat template;
* the kernel text: its weight statements, run with one Python float operation
  per __dXXX_rn, give keys_weights bit for bit; its sums and positions are the
  documented statements; every double operation is __dadd_rn, __dsub_rn or
  __dmul_rn; the session compiles it, and the NumPy twin has the interface of
  the CUDA maker;
* the CPU substitute KeysTemplateWarp: the product's footprint decisions
  (None exactly where the product's function returns None), the worker's
  reference templates float32 bit for bit at the subset sizes 5 to 41 for
  rotated, stretched, sheared, quarter-turn and small starts, NaN templates
  for a non-finite pixel in the box and the unchanged template for one just
  outside, its counts, its float64 image made once per reference, threads,
  and the substitution of the product's function.

tests/test_gpu_progressive_warp_cuda.py fixes the CUDA kernel to the NumPy
reference bit for bit on a real GPU. No GPU is needed here.
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from scripts.gpu_qualification import keys_template_warp as substitute
from src.core import progressive_dic as product
from src.gpu_worker.shinari_gpu_zncc import progressive_carryover_backend as pcb
from src.gpu_worker.shinari_gpu_zncc import progressive_warp as pw

WORKER_PATH = Path(pw.__file__)
SUBSTITUTE_PATH = Path(substitute.__file__)

HEIGHT, WIDTH = 128, 144
SIZES = (5, 9, 13, 17, 21, 25, 29, 33, 41)
NAN_BITS = 0x7fc00000


def _speckle(rng, shape=(HEIGHT, WIDTH)):
    """A smooth float32 speckle image of brightness 0..255 (a box blur of uniform noise)."""
    noise = rng.uniform(0.0, 255.0, (shape[0] + 4, shape[1] + 4))
    smooth = sum(noise[i:i + shape[0], j:j + shape[1]] for i in range(5) for j in range(5)) / 25.0
    scaled = (smooth - smooth.min()) / (smooth.max() - smooth.min()) * 255.0
    return scaled.astype(np.float32)


def _rotation(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return (c - 1.0, -s, s, c - 1.0)


def _stretch(sx, sy, angle):
    """Gradients of a stretch by (sx, sy) followed by a rotation by ``angle`` (radians)."""
    c, s = math.cos(angle), math.sin(angle)
    return (sx * c - 1.0, -sy * s, sx * s, sy * c - 1.0)


# Starts the chain meets (du/dx, du/dy, dv/dx, dv/dy), three of each kind.
START_KINDS = {
    "small": [(0.004, -0.001, 0.002, -0.003), (-0.013, 0.008, 0.011, 0.006),
              (0.021, 0.0, -0.017, 0.019)],
    "rotation25": [_rotation(25.0), _rotation(-25.0), _rotation(24.3)],
    "stretch": [(0.06, 0.0, 0.0, -0.04), (-0.05, 0.0, 0.0, 0.08), _stretch(1.12, 0.91, 0.3)],
    "shear": [(0.0, 0.05, 0.0, 0.0), (0.0, 0.0, -0.07, 0.0), (0.0, 0.12, 0.09, 0.0)],
    "quarter": [_rotation(90.0), _rotation(-90.0), _rotation(89.5)],
}


def _bits(value):
    return None if value is None else np.asarray(value, dtype=np.float64).tobytes()


def _u32(array):
    return np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)


def _filled(reference):
    """The float64 reference with its non-finite pixels set to the median of the finite ones."""
    image = np.asarray(reference, dtype=np.float32).astype(np.float64)
    finite = np.isfinite(image)
    if not finite.all():
        image[~finite] = float(np.median(image[finite])) if finite.any() else 0.0
    return image


# ------------------------------------------------------------------ the formula in Python floats

def _python_weights(t):
    """Keys' weights of OpenCV's interpolateCubic (a = -0.75), written out in Python floats."""
    t1 = t + 1.0
    m = -0.75 * t1
    m = m - (-3.75)
    m = m * t1
    m = m + (-6.0)
    m = m * t1
    w0 = m - (-3.0)
    n = 1.25 * t
    n = n - 2.25
    n = n * t
    n = n * t
    w1 = n + 1.0
    u = 1.0 - t
    q = 1.25 * u
    q = q - 2.25
    q = q * u
    q = q * u
    w2 = q + 1.0
    w3 = ((1.0 - w0) - w1) - w2
    return (w0, w1, w2, w3)


def _python_template(rows, cx, cy, inverse, size, box, seen_t):
    """One template pixel by pixel in Python floats (math.floor, binary64 operations), then float32.

    ``rows`` is the filled float64 reference as nested lists, ``box`` the
    footprint box (x0, y0, x1, y1) of the point: every tap must lie in it.
    """
    height, width = len(rows), len(rows[0])
    x0, y0, x1, y1 = (int(v) for v in box)
    b11, b12 = float(inverse[0][0]), float(inverse[0][1])
    b21, b22 = float(inverse[1][0]), float(inverse[1][1])
    half = size // 2
    out = np.empty((size, size), dtype=np.float32)
    for r in range(size):
        for c in range(size):
            dx = float(c - half)
            dy = float(r - half)
            x = float(cx) + ((b11 * dx) + (b12 * dy))
            y = float(cy) + ((b21 * dx) + (b22 * dy))
            fx0 = float(math.floor(x))
            fy0 = float(math.floor(y))
            ix, iy = int(fx0), int(fy0)
            tx, ty = x - fx0, y - fy0
            seen_t.extend((tx, ty))
            assert x0 <= ix - 1 and ix + 2 <= x1 and y0 <= iy - 1 and iy + 2 <= y1
            wx = _python_weights(tx)
            wy = _python_weights(ty)
            sums = []
            for j in range(4):
                line = rows[min(max(iy - 1 + j, 0), height - 1)]
                acc = None
                for i in range(4):
                    term = line[min(max(ix - 1 + i, 0), width - 1)] * (wy[j] * wx[i])
                    acc = term if acc is None else acc + term
                sums.append(acc)
            out[r, c] = np.float32(((sums[0] + sums[1]) + sums[2]) + sums[3])
    return out


def test_reference_is_the_formula_in_python_floats_bit_for_bit():
    rng = np.random.default_rng(20261320)
    reference = _speckle(rng)
    reference[5, 7] = np.nan   # far from every point: only the median fill sees it
    filled = _filled(reference)
    prepared = pw.prepare_keys_reference(reference)
    assert prepared.image.dtype == np.float64 and prepared.image.flags.c_contiguous
    assert prepared.image.tobytes() == filled.tobytes()
    assert not prepared.image.flags.writeable and not prepared.nonfinite_table.flags.writeable
    rows = filled.tolist()
    seen_t = []
    checked = 0
    for size in (5, 33):
        for kind, gradients in START_KINDS.items():
            # Quarter turns near the left edge: x stays below 8 there, so a
            # position 2^-53 * dx below a whole pixel survives the addition of
            # cx and gives t = 1 - 1.8e-15 (farther right it rounds to t = 0).
            centres = np.asarray([[20, 64], [22, 60], [21, 67]] if kind == "quarter"
                                 else [[72, 64], [69, 61], [75, 67]], dtype=np.int64)
            inverses, warp = pw.warp_inverses(np.asarray(gradients, dtype=np.float64))
            assert warp.all(), kind
            stage = pw.keys_warp_templates(prepared, centres, size, inverses, warp)
            inside, boxes = pw.warp_footprints(centres, size, inverses, reference.shape)
            assert inside.all() and (stage.codes == pw.WARP_APPLIED).all(), (size, kind)
            assert not stage.nonfinite.any() and np.isfinite(stage.templates).all()
            for j in range(len(centres)):
                want = _python_template(rows, int(centres[j, 0]), int(centres[j, 1]),
                                        inverses[j].tolist(), size, boxes[j], seen_t)
                assert _u32(stage.templates[j]).tobytes() == _u32(want).tobytes(), (size, kind, j)
                checked += 1
    assert checked == 2 * len(START_KINDS) * 3
    # Pixels at whole positions (t = 0 exactly) and just below the next pixel.
    assert 0.0 in seen_t and max(seen_t) > 1.0 - 1.0e-12


def test_weights_are_exact_at_zero_and_a_quarter_and_on_a_ramp():
    w = pw.keys_weights(np.asarray([0.0, 0.25]))
    assert w.dtype == np.float64 and w.shape == (2, 4)
    assert w[0].tolist() == [0.0, 1.0, 0.0, 0.0] and not np.signbit(w[0]).any()
    assert w[1].tolist() == [-0.10546875, 0.87890625, 0.26171875, -0.03515625]
    assert list(_python_weights(0.0)) == w[0].tolist()
    assert list(_python_weights(0.25)) == w[1].tolist()
    assert pw.keys_weights(0.25).shape == (4,)
    # f(k) = k at the taps -1, 0, 1, 2, summed from the first product as a row is.
    taps = (-1.0, 0.0, 1.0, 2.0)
    acc = taps[0] * w[1, 0]
    for i in range(1, 4):
        acc = acc + taps[i] * w[1, i]
    assert acc == 0.296875
    # Through a template: the ramp I(y, x) = x at x = cx + 1.25 gives cx + 1.296875.
    ramp = np.tile(np.arange(WIDTH, dtype=np.float32), (HEIGHT, 1))
    prepared = pw.prepare_keys_reference(ramp)
    inverse = np.asarray([[[1.25, 0.0], [0.0, 1.0]]], dtype=np.float64)
    made = pw.kernel_templates(prepared, np.asarray([[40, 50]], dtype=np.int64), 5, inverse,
                               np.zeros(1, dtype=bool))
    assert made[0, 2, 3] == np.float32(41.296875)   # dx = 1: x = 41.25
    assert made[0, 2, 2] == np.float32(40.0)        # dx = 0: a whole pixel reads itself
    assert made[0, 2, 1] == np.float32(38.703125)   # dx = -1: x = 38.75, t = 0.75


# ------------------------------------------------------------------ the direction against OpenCV

ONE_32_INVERSES = [
    ((35 / 32, -5 / 32), (2 / 32, 28 / 32)),
    ((30 / 32, 6 / 32), (-7 / 32, 31 / 32)),
    ((27 / 32, -16 / 32), (16 / 32, 27 / 32)),
    ((1.0, 8 / 32), (0.0, 1.0)),
    ((40 / 32, 0.0), (0.0, 36 / 32)),
    ((24 / 32, 3 / 32), (-1 / 32, 26 / 32)),
]
DIRECTION_CENTRES = np.asarray([[70, 60], [60, 70], [80, 64]], dtype=np.int64)


def _cpu_and_keys(reference, inverse, size, centres=DIRECTION_CENTRES):
    """The product's CPU templates and the Keys reference of the same points and A^-1."""
    prepared = pw.prepare_keys_reference(reference)
    inverses = np.asarray([inverse] * len(centres), dtype=np.float64)
    stage = pw.keys_warp_templates(prepared, centres, size, inverses,
                                   np.ones(len(centres), dtype=bool))
    cpu = [product.warped_reference_template(reference, (int(cx), int(cy)), size, inverse)
           for cx, cy in centres.tolist()]
    assert all(t is not None for t in cpu) and (stage.codes == pw.WARP_APPLIED).all()
    return stage.templates, np.stack(cpu)


def test_direction_matches_the_product_cpu_where_every_position_is_a_multiple_of_1_32():
    rng = np.random.default_rng(20261321)
    reference = _speckle(rng)
    worst = 0.0
    for size in (5, 9, 17, 33):
        for inverse in ONE_32_INVERSES:
            x, y = pw.bspline5_template_coordinates(
                DIRECTION_CENTRES, size, np.asarray([inverse] * 3, dtype=np.float64))
            assert np.array_equal(x * 32.0, np.round(x * 32.0))
            assert np.array_equal(y * 32.0, np.round(y * 32.0))
            ours, cpu = _cpu_and_keys(reference, inverse, size)
            assert cpu.dtype == np.float32 and cpu.shape == ours.shape
            worst = max(worst, float(np.abs(ours.astype(np.float64) - cpu).max()))
    assert worst <= 2.0e-3, worst
    # The comparison sees a wrong direction: the transposed template is far off.
    ours, cpu = _cpu_and_keys(reference, ONE_32_INVERSES[3], 17)
    assert float(np.abs(np.swapaxes(ours, 1, 2).astype(np.float64) - cpu).max()) > 1.0


def test_integer_positions_give_the_product_cpu_template_bit_for_bit():
    rng = np.random.default_rng(20261322)
    reference = _speckle(rng)
    quarter = pw.template_warp_inverse((-1.0, -1.0, 1.0, -1.0))
    minus_quarter = pw.template_warp_inverse((-1.0, 1.0, -1.0, -1.0))
    half_turn = pw.template_warp_inverse((-2.0, 0.0, 0.0, -2.0))
    assert quarter == ((0.0, 1.0), (-1.0, 0.0)) and minus_quarter == ((0.0, -1.0), (1.0, 0.0))
    assert half_turn == ((-1.0, 0.0), (0.0, -1.0))
    identity = ((1.0, 0.0), (0.0, 1.0))   # not a start the chain warps; positions are whole
    for size in SIZES:
        for inverse in (quarter, minus_quarter, half_turn, identity):
            ours, cpu = _cpu_and_keys(reference, inverse, size)
            assert _u32(ours).tobytes() == _u32(cpu).tobytes(), (size, inverse)


def test_general_starts_are_recorded_against_the_product_cpu(record_property):
    rng = np.random.default_rng(20261323)
    reference = _speckle(rng)
    starts = {kind: rows[0] for kind, rows in START_KINDS.items()}
    starts["rotation5"] = _rotation(5.0)
    records = {}
    for kind, gradient in starts.items():
        inverse = pw.template_warp_inverse(gradient)
        diffs = []
        for size in (9, 17, 33):
            ours, cpu = _cpu_and_keys(reference, inverse, size)
            assert np.isfinite(ours).all() and np.isfinite(cpu).all()
            diffs.append((ours.astype(np.float64) - cpu).ravel())
        values = np.concatenate(diffs)
        records[kind] = {"max_abs": float(np.abs(values).max()),
                         "rms": float(math.sqrt(float(np.mean(values * values)))),
                         "pixels": int(values.size)}
    print("KEYS_CV2_GENERAL " + json.dumps(records, sort_keys=True))
    record_property("keys_cv2_general", json.dumps(records, sort_keys=True))
    assert set(records) == set(starts)


# ------------------------------------------------------------------ non-finite pixels

def test_a_nonfinite_pixel_in_the_box_gives_nan_and_one_just_outside_changes_nothing():
    rng = np.random.default_rng(20261324)
    base = _speckle(rng)
    centre = np.asarray([[60, 60]], dtype=np.int64)
    inverse, warp = pw.warp_inverses(np.asarray([_rotation(25.0)]))
    for size in (33, 25, 13):
        inside, boxes = pw.warp_footprints(centre, size, inverse, base.shape)
        assert inside[0]
        x0, y0, x1, y1 = (int(v) for v in boxes[0])
        mid_x, mid_y = (x0 + x1) // 2, (y0 + y1) // 2
        # In the box (a corner and two edges the taps may never read): NaN everywhere.
        for (row, col), value in zip(((y0, x0), (mid_y, x1), (y1, mid_x)), (np.nan, np.inf, -np.inf)):
            image = base.copy()
            image[row, col] = value
            stage = pw.keys_warp_templates(pw.prepare_keys_reference(image), centre, size,
                                           inverse, warp)
            assert stage.codes[0] == pw.WARP_APPLIED and stage.nonfinite[0], (size, row, col)
            assert (_u32(stage.templates[0]) == NAN_BITS).all()
            assert not stage.flat[0] and not stage.croppable[0]
        # One pixel beyond each side of the box: finite, whatever that pixel holds.
        plain = pw.keys_warp_templates(pw.prepare_keys_reference(base), centre, size, inverse, warp)
        for row, col in ((mid_y, x0 - 1), (mid_y, x1 + 1), (y0 - 1, mid_x), (y1 + 1, mid_x)):
            for value in (np.nan, 0.0, 255.0, 1.0e6):
                image = base.copy()
                image[row, col] = value
                prepared = pw.prepare_keys_reference(image)
                stage = pw.keys_warp_templates(prepared, centre, size, inverse, warp)
                assert stage.codes[0] == pw.WARP_APPLIED and not stage.nonfinite[0]
                assert np.isfinite(stage.templates[0]).all()
                assert stage.templates.tobytes() == plain.templates.tobytes(), (size, row, col, value)
                twin, kernel_ms = pw.HostTemplateWarp(image).templates(
                    centre, size, inverse, np.zeros(1, dtype=bool))
                assert twin.tobytes() == plain.templates.tobytes() and kernel_ms == 0.0


# ------------------------------------------------------------------ crops, flatness, decisions

def _mixed_inverses(rng, count):
    rows = []
    for kind_rows in START_KINDS.values():
        rows += kind_rows
    rows += [_rotation(float(a)) for a in rng.uniform(-180.0, 180.0, count)]
    rows += [_stretch(sx, sy, a) for sx, sy, a in zip(rng.uniform(0.7, 1.4, count),
                                                     rng.uniform(0.7, 1.4, count),
                                                     rng.uniform(-0.9, 0.9, count))]
    inverses, warp = pw.warp_inverses(np.asarray(rows, dtype=np.float64))
    return inverses[warp]


def test_the_centre_crop_of_33_is_the_template_made_at_each_smaller_size():
    rng = np.random.default_rng(20261325)
    reference = _speckle(rng, (160, 176))
    reference[80, 88] = np.nan   # some points hold it in their box: not croppable
    prepared = pw.prepare_keys_reference(reference)
    population = _mixed_inverses(rng, 8)
    k = 160
    centres = np.column_stack((rng.integers(30, 146, k), rng.integers(30, 130, k))).astype(np.int64)
    inverses = population[rng.integers(0, len(population), k)]
    warp = np.ones(k, dtype=bool)
    big = pw.keys_warp_templates(prepared, centres, 33, inverses, warp)
    keep = big.croppable
    assert keep.sum() > 40 and big.nonfinite.any()
    for size in (5, 9, 13, 17, 21, 25, 29):
        direct = pw.keys_warp_templates(prepared, centres, size, inverses, warp)
        assert (direct.codes[keep] == pw.WARP_APPLIED).all() and not direct.nonfinite[keep].any()
        cut = pw.crop_templates(big.templates[keep], size)
        assert cut.tobytes() == direct.templates[keep].tobytes(), size


def test_a_constant_region_gives_an_exactly_constant_template_that_is_flat():
    rng = np.random.default_rng(20261326)
    reference = _speckle(rng)
    reference[30:100, 40:110] = 255.0
    reference[100:128, 110:144] = 37.25
    prepared = pw.prepare_keys_reference(reference)
    gradients = [_rotation(25.0), (0.013, -0.008, 0.006, 0.011), (0.06, 0.0, 0.0, -0.04),
                 (0.0, 0.05, 0.0, 0.0)]
    inverses, warp = pw.warp_inverses(np.asarray(gradients, dtype=np.float64))
    for size, centre, level in ((21, (75, 65), 255.0), (9, (127, 114), 37.25)):
        centres = np.asarray([centre] * len(gradients), dtype=np.int64)
        stage = pw.keys_warp_templates(prepared, centres, size, inverses, warp)
        assert (stage.codes == pw.WARP_APPLIED).all()
        assert (stage.templates == np.float32(level)).all(), size
        assert stage.flat.all() and pw.templates_are_flat(stage.templates).all()
    # A speckle point is not flat.
    speckled = pw.keys_warp_templates(prepared, np.asarray([[20, 20]], dtype=np.int64), 9,
                                      inverses[:1], warp[:1])
    assert speckled.codes[0] == pw.WARP_APPLIED and not speckled.flat[0]


def _gradient_rows(rng, count):
    """Gradients the chain meets, and the cases that keep the plain template."""
    rows = [tuple(row) for row in rng.normal(0.0, 0.02, (count, 4))]
    rows += [_rotation(float(a)) for a in rng.uniform(-180.0, 180.0, count)]
    rows += [_stretch(sx, sy, a) for sx, sy, a in zip(rng.uniform(0.6, 1.6, count),
                                                     rng.uniform(0.6, 1.6, count),
                                                     rng.uniform(-0.9, 0.9, count))]
    for g in rng.uniform(-0.8, 0.8, count):
        rows += [(0.0, float(g), 0.0, 0.0), (0.0, 0.0, float(g), 0.0)]
    rows += [(0.0, 0.0, 0.0, 0.0), (math.nan, 0.0, 0.0, 0.0), (0.0, math.inf, 0.0, 0.0),
             (-1.0, 0.0, 0.0, 0.0), (-2.0, 0.0, 0.0, 0.0), (0.0, 2.0, 2.0, 0.0),
             (5e-324, 0.0, -5e-324, 0.0), _rotation(90.0), (-1.0, -1.0, 1.0, -1.0)]
    return rows


def test_warp_and_footprint_decisions_are_the_product_functions():
    rng = np.random.default_rng(20261327)
    reference = _speckle(rng)
    prepared = pw.prepare_keys_reference(reference)
    rows = _gradient_rows(rng, 12)
    for row in rows:
        assert _bits(pw.template_warp_inverse(row)) == _bits(product.template_warp_inverse(row)), row
    inverses, warp = pw.warp_inverses(np.asarray(rows, dtype=np.float64))
    assert warp.any() and not warp.all()
    counts = dict(plain=0, outside=0, applied=0)
    for size in SIZES:
        k = 240
        pick = rng.integers(0, len(rows), k)
        centres = np.column_stack((rng.integers(-3, WIDTH + 3, k),
                                   rng.integers(-3, HEIGHT + 3, k))).astype(np.int64)
        stage = pw.keys_warp_templates(prepared, centres, size, inverses[pick], warp[pick])
        for j in range(k):
            if not warp[pick[j]]:
                want = pw.WARP_PLAIN
            else:
                inverse = tuple(tuple(v) for v in inverses[pick[j]].tolist())
                made = product.warped_reference_template(
                    reference, (int(centres[j, 0]), int(centres[j, 1])), size, inverse)
                want = pw.WARP_OUTSIDE if made is None else pw.WARP_APPLIED
            assert stage.codes[j] == want, (size, j)
        counts["plain"] += int((stage.codes == pw.WARP_PLAIN).sum())
        counts["outside"] += int((stage.codes == pw.WARP_OUTSIDE).sum())
        counts["applied"] += int((stage.codes == pw.WARP_APPLIED).sum())
        # Every tap of a point inside lies in its footprint box: the clamp changes nothing.
        applied = np.flatnonzero(stage.codes == pw.WARP_APPLIED)
        assert applied.size, size
        inside, boxes = pw.warp_footprints(centres[applied], size, inverses[pick][applied],
                                           reference.shape)
        assert inside.all()
        x, y = pw.bspline5_template_coordinates(centres[applied], size, inverses[pick][applied])
        fx, fy = np.floor(x), np.floor(y)
        assert (fx.min(axis=(1, 2)) - 1 >= boxes[:, 0]).all()
        assert (fx.max(axis=(1, 2)) + 2 <= boxes[:, 2]).all()
        assert (fy.min(axis=(1, 2)) - 1 >= boxes[:, 1]).all()
        assert (fy.max(axis=(1, 2)) + 2 <= boxes[:, 3]).all()
    assert all(value > 50 for value in counts.values()), counts


# ------------------------------------------------------------------ the kernel text and the twin

def _function_body(source, signature):
    """The text between the braces of the function that ``signature`` starts."""
    start = source.index(signature)
    open_at = source.index("{", start)
    depth = 0
    for index in range(open_at, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[open_at + 1:index]
    raise AssertionError(f"unbalanced braces after {signature}")


def _statements(body):
    return [line.split("//", 1)[0].strip() for line in body.splitlines()
            if line.split("//", 1)[0].strip()]


def test_kernel_weight_statements_run_in_python_give_keys_weights_bit_for_bit():
    source = pw.keys_warp_kernel_source()
    lines = _statements(_function_body(source, "void keys_weights(const double t, double* w)"))
    t = np.concatenate((np.asarray([0.0, 0.25, 0.5, 0.75, 1.0 - 2.0 ** -52, 2.0 ** -52]),
                        np.arange(32) / 32.0,
                        np.random.default_rng(20261328).uniform(0.0, 1.0, 2000)))
    env = {"__dadd_rn": lambda a, b: a + b, "__dsub_rn": lambda a, b: a - b,
           "__dmul_rn": lambda a, b: a * b, "t": t, "w": [None] * 4}
    for line in lines:
        assert line.endswith(";") and "__d" in line, line
        statement = re.sub(r"^(const\s+)?double\s+", "", line[:-1])
        # Nothing but the three rounded operations, names and constants.
        bare = re.sub(r"(?<=[(,])\s*-?\d+\.\d+", "", statement.split("=", 1)[1])
        assert not re.search(r"[-+*/]", bare), line
        exec(statement, {"__builtins__": {}}, env)
    got = np.stack(env["w"], axis=-1)
    assert got.tobytes() == pw.keys_weights(t).tobytes()


def test_kernel_text_is_the_documented_operations():
    source = pw.keys_warp_kernel_source()
    assert pw.WARP_KERNEL_NAME == "progressive_warp_keys" and pw.WARP_KERNEL_THREADS == 128
    assert pcb.TEMPLATE_SOURCE == "cuda-keys-f64"
    assert source.count('extern "C" __global__ void progressive_warp_keys(') == 1
    assert source.count("__global__") == 1
    for absent in ("__shared__", "#define", "#include", "sample_frame", "coeffs"):
        assert absent not in source, absent
    assert re.search(r"\bfma\b", source) is None
    sample = _statements(_function_body(source, "double keys_sample("))
    for line in (
            "const double fx0 = floor(x);", "const double fy0 = floor(y);",
            "const int ix = (int)fx0;", "const int iy = (int)fy0;",
            "keys_weights(__dsub_rn(x, fx0), wx);", "keys_weights(__dsub_rn(y, fy0), wy);",
            "for (int i = 0; i < 4; ++i) col[i] = keys_clamp(ix - 1 + i, width);",
            "const double* line = image + (size_t)keys_clamp(iy - 1 + j, height) * (size_t)width;",
            "double acc = __dmul_rn(line[col[0]], __dmul_rn(wy[j], wx[0]));",
            "acc = __dadd_rn(acc, __dmul_rn(line[col[1]], __dmul_rn(wy[j], wx[1])));",
            "acc = __dadd_rn(acc, __dmul_rn(line[col[2]], __dmul_rn(wy[j], wx[2])));",
            "acc = __dadd_rn(acc, __dmul_rn(line[col[3]], __dmul_rn(wy[j], wx[3])));",
            "sums[j] = acc;",
            "return __dadd_rn(__dadd_rn(__dadd_rn(sums[0], sums[1]), sums[2]), sums[3]);"):
        assert line in sample, line
    clamp = _statements(_function_body(source, "int keys_clamp(const int k, const int limit)"))
    assert clamp == ["return k < 0 ? 0 : (k >= limit ? limit - 1 : k);"]
    kernel = _statements(_function_body(source, "void progressive_warp_keys("))
    quintic = _statements(_function_body(pw.bspline5_warp_kernel_source(),
                                         "void progressive_warp_bspline5("))
    # The Keys kernel is the unused quintic kernel with only its sampler changed.
    assert [line.replace("keys_sample(image, height, width, x, y)",
                         "sample_frame((const float*)0, coeffs, height, width, x, y)")
            for line in kernel] == quintic
    for line in ("const double x = __dadd_rn(cx, __dadd_rn(__dmul_rn(b11, dx), __dmul_rn(b12, dy)));",
                 "const double y = __dadd_rn(cy, __dadd_rn(__dmul_rn(b21, dx), __dmul_rn(b22, dy)));",
                 "out[i] = __double2float_rn(keys_sample(image, height, width, x, y));",
                 "const float nan_value = __int_as_float(0x7fc00000);"):
        assert line in kernel, line
    assert int(np.float32(np.nan).view(np.uint32)) == NAN_BITS
    # Every double of the sampler and the kernel goes through the rounded operations.
    for name in ("fx0", "fy0", "acc", "cx", "cy", "b11", "b12", "b21", "b22", "dx", "dy", "x", "y"):
        for body in (sample, kernel):
            for line in body:
                assert re.search(rf"\b{name}\s*[-+*/]|[-+*/]\s*{name}\b", line) is None, (name, line)
    signature = re.search(r"void progressive_warp_keys\(([^)]*)\)", source).group(1)
    quintic_signature = re.search(r"void progressive_warp_bspline5\(([^)]*)\)",
                                  pw.bspline5_warp_kernel_source()).group(1)
    assert signature.replace("image", "coeffs") == quintic_signature


def test_session_compiles_the_keys_kernel_and_the_twin_has_its_interface():
    init = inspect.getsource(pcb.CudaTemplateWarp.__init__)
    assert "keys_warp_kernel_source()" in init and "WARP_KERNEL_NAME" in init
    assert "bspline5_coefficients" not in init and "_PREFILTER_SOURCE" not in init
    for name in ("self.image =", "self.table =", "self.has_nonfinite =", "self.shape =",
                 "self.closed = False"):
        assert name in init, name
    assert "self.image," in inspect.getsource(pcb.CudaTemplateWarp.templates)
    for name in ("templates", "close"):
        ours = list(inspect.signature(getattr(pw.HostTemplateWarp, name)).parameters)
        cuda = list(inspect.signature(getattr(pcb.CudaTemplateWarp, name)).parameters)
        assert ours == cuda, name
    rng = np.random.default_rng(20261329)
    reference = _speckle(rng)
    reference[10, 12] = np.nan
    twin = pw.HostTemplateWarp(reference)
    prepared = pw.prepare_keys_reference(reference)
    assert isinstance(twin.prepared, pw.KeysReference)
    assert np.array_equal(twin.table, pw.nonfinite_integral(reference))
    assert twin.has_nonfinite and twin.shape == reference.shape
    assert not pw.HostTemplateWarp(_speckle(rng)).has_nonfinite
    centres = np.asarray([[56, 48], [30, 40]], dtype=np.int64)
    inverses, _warp = pw.warp_inverses(np.asarray([_rotation(20.0), (0.05, 0.0, 0.0, -0.05)]))
    bad = np.asarray([False, True])
    made, kernel_ms = twin.templates(centres, 17, inverses, bad)
    assert kernel_ms == 0.0
    assert made.tobytes() == pw.kernel_templates(prepared, centres, 17, inverses, bad).tobytes()
    assert (_u32(made[1]) == NAN_BITS).all() and np.isfinite(made[0]).all()
    twin.close()
    assert twin.closed
    with pytest.raises(RuntimeError, match="closed"):
        twin.templates(centres, 17, inverses, bad)


@pytest.mark.parametrize("changes, message", [
    (dict(subset_size=8), "odd"),
    (dict(subset_size=True), "odd"),
    (dict(prepared=np.zeros((40, 40))), "prepare_keys_reference"),
    (dict(prepared="bspline5"), "prepare_keys_reference"),
    (dict(centers=np.asarray([[20.0, 20.0], [21.0, 19.0]])), "integer"),
    (dict(inverses=np.zeros((2, 2, 2), np.float32)), "float64"),
    (dict(inverses=np.zeros((3, 2, 2))), "float64"),
    (dict(nonfinite=np.asarray([1, 0])), "boolean"),
    (dict(nonfinite=np.asarray([True])), "boolean"),
])
def test_kernel_templates_rejects_malformed_arguments(changes, message):
    reference = np.zeros((40, 40), np.float32)
    inverses, _warp = pw.warp_inverses(np.asarray([[0.01, 0.0, 0.0, 0.01], [0.02, 0.0, 0.0, 0.0]]))
    arguments = dict(prepared=pw.prepare_keys_reference(reference),
                     centers=np.asarray([[20, 20], [21, 19]], dtype=np.int64), subset_size=9,
                     inverses=inverses, nonfinite=np.zeros(2, dtype=bool))
    changes = dict(changes)
    if isinstance(changes.get("prepared"), str):
        # The unused quintic reference is not a Keys reference.
        changes["prepared"] = pw.prepare_bspline5_reference(reference)
    arguments.update(changes)
    with pytest.raises(ValueError, match=message):
        pw.kernel_templates(arguments["prepared"], arguments["centers"], arguments["subset_size"],
                            arguments["inverses"], arguments["nonfinite"])
    with pytest.raises(ValueError, match="float64"):
        pw.sample_keys_templates(np.zeros((40, 40), np.float32), arguments["centers"], 9,
                                 inverses)


def test_empty_kernel_templates():
    prepared = pw.prepare_keys_reference(np.zeros((40, 40), np.float32))
    made = pw.kernel_templates(prepared, np.zeros((0, 2), np.int64), 5, np.zeros((0, 2, 2)),
                               np.zeros(0, bool))
    assert made.shape == (0, 5, 5) and made.dtype == np.float32
    stage = pw.keys_warp_templates(prepared, np.zeros((0, 2), np.int64), 5, np.zeros((0, 2, 2)),
                                   np.zeros(0, bool))
    assert stage.templates.shape == (0, 5, 5) and stage.applied_count == 0


# ==================================================================================
# Checks that hold for every kernel (footprints, non-finite table, crops,
# flatness, argument checks), run with the Keys reference.
# ==================================================================================

FP_HEIGHT, FP_WIDTH = 96, 112
# Subset sizes of the default sequences (33 down to 17 or 9) and beyond.
FP_SIZES = (5, 9, 15, 17, 21, 25, 29, 33, 41)
KEYS_NAMES = (
    "_reference32", "bspline5_fill_nonfinite", "nonfinite_integral", "boxes_hold_nonfinite",
    "warp_footprints", "bspline5_template_coordinates", "StageTemplates", "crop_templates",
    "_checked_flags", "templates_are_flat", "keys_weights", "KeysReference",
    "prepare_keys_reference", "_keys_sample", "sample_keys_templates", "kernel_templates",
    "HostTemplateWarp", "keys_warp_templates", "keys_warp_kernel_source",
)


def _fp_reference(rng, dtype=np.float32, shape=(FP_HEIGHT, FP_WIDTH)):
    """A smooth speckle image: 8-bit, or float32 with fractions."""
    smooth = ndimage.gaussian_filter(rng.uniform(0.0, 255.0, shape), 1.3, mode="mirror")
    scaled = (smooth - smooth.min()) / (smooth.max() - smooth.min()) * 240.0 + 6.0
    if dtype == np.uint8:
        return np.rint(scaled).astype(np.uint8)
    return scaled.astype(np.float32)


def _warping_rows(rng, count):
    """Gradients that warp the template: small, rotated (many beyond 35 degrees), stretched, sheared."""
    rows = [tuple(float(v) for v in row) for row in rng.normal(0.0, 0.02, (count, 4))]
    rows += [_rotation(float(angle)) for angle in rng.uniform(-180.0, 180.0, count)]
    rows += [_rotation(angle) for angle in (5.0, 15.0, 25.0, 35.0, -35.0, 40.0, 60.0, 90.0, 135.0, -150.0)]
    for sx, sy, angle in zip(rng.uniform(0.6, 1.6, count), rng.uniform(0.6, 1.6, count),
                             rng.uniform(-0.9, 0.9, count)):
        c, s = math.cos(angle), math.sin(angle)
        rows.append((sx * c - 1.0, -sy * s, sx * s, sy * c - 1.0))  # stretch, then rotation
    for g in rng.uniform(-0.8, 0.8, count):
        rows.append((0.0, float(g), 0.0, 0.0))  # shear
        rows.append((0.0, 0.0, float(g), 0.0))
    rows += [(0.05, 0.0, 0.0, 0.0), (-0.05, 0.0, 0.0, 0.0), (0.0, 0.05, 0.0, 0.0),
             (1e-300, 0.0, 0.0, 0.0), (5e-324, 0.0, -5e-324, 0.0), (-0.5, 0.0, 0.0, -0.5),
             (3.0, 0.0, 0.0, 3.0), (0.004, -0.001, 0.002, -0.003), (0.25, 0.1, -0.05, -0.2)]
    return [row for row in rows if product.template_warp_inverse(row) is not None]


def _inverse_array(rows):
    return np.asarray([product.template_warp_inverse(row) for row in rows], dtype=np.float64)


def _fp_centres(rng, count):
    points = [(int(x), int(y)) for x, y in zip(rng.integers(0, FP_WIDTH, count),
                                               rng.integers(0, FP_HEIGHT, count))]
    points += [(0, 0), (FP_WIDTH - 1, FP_HEIGHT - 1), (0, FP_HEIGHT - 1), (FP_WIDTH - 1, 0),
               (20, FP_HEIGHT // 2), (FP_WIDTH - 21, FP_HEIGHT // 2), (FP_WIDTH // 2, 20),
               (FP_WIDTH // 2, FP_HEIGHT - 21), (FP_WIDTH // 2, FP_HEIGHT // 2)]
    return points


def _pairs(centres, rows):
    """Every centre with every gradient row: centres (n, 2), inverses (n, 2, 2), row index."""
    cc = np.repeat(np.asarray(centres, dtype=np.int64), len(rows), axis=0)
    ii = np.tile(_inverse_array(rows), (len(centres), 1, 1))
    index = np.tile(np.arange(len(rows)), len(centres))
    return cc, ii, index


# ------------------------------------------------------------------ footprints

def test_footprints_are_inside_exactly_where_the_product_makes_a_template():
    rng = np.random.default_rng(20261120)
    reference = _fp_reference(rng)
    rows = _warping_rows(rng, 24)
    centres = _fp_centres(rng, 30)
    counts = {"inside": 0, "outside": 0}
    for size in FP_SIZES:
        cc, ii, index = _pairs(centres, rows)
        inside, boxes = pw.warp_footprints(cc, size, ii, reference.shape)
        assert inside.dtype == np.bool_ and inside.shape == (len(cc),)
        assert boxes.dtype == np.int64 and boxes.shape == (len(cc), 4)
        for j in range(len(cc)):
            inverse = product.template_warp_inverse(rows[index[j]])
            made = product.warped_reference_template(reference, (int(cc[j, 0]), int(cc[j, 1])), size,
                                                     inverse)
            assert bool(inside[j]) == (made is not None), (size, cc[j].tolist(), rows[index[j]])
            counts["inside" if inside[j] else "outside"] += 1
        assert not boxes[~inside].any()
    assert counts["inside"] > 3000 and counts["outside"] > 3000


@pytest.mark.parametrize("row", [
    _rotation(40.0), (0.25, 0.1, -0.05, -0.2), (-0.5, 0.0, 0.0, -0.5),
    (0.0, 0.05, 0.0, 0.0), (0.05, 0.0, 0.0, 0.0),
])
@pytest.mark.parametrize("size", [5, 17, 33])
def test_footprints_cross_the_image_edges_where_the_product_does(row, size):
    rng = np.random.default_rng(20261121)
    reference = _fp_reference(rng)
    inverse = product.template_warp_inverse(row)
    for axis, length in ((0, FP_WIDTH), (1, FP_HEIGHT)):
        centres = np.zeros((length, 2), dtype=np.int64)
        centres[:, axis] = np.arange(length)
        centres[:, 1 - axis] = (FP_HEIGHT if axis == 0 else FP_WIDTH) // 2
        inverses = np.repeat(np.asarray([inverse], dtype=np.float64), length, axis=0)
        inside, _ = pw.warp_footprints(centres, size, inverses, reference.shape)
        want = np.asarray([product.warped_reference_template(reference, (int(x), int(y)), size, inverse)
                           is not None for x, y in centres])
        assert np.array_equal(inside, want), axis
        if want.any():
            first, last = np.flatnonzero(want)[[0, -1]]
            # One run of inside centres, with outside centres on both sides.
            assert want[first:last + 1].all() and 0 < first and last < length - 1


def test_every_keys_tap_of_a_point_inside_lies_in_its_footprint_box():
    """The four taps (floor - 1 .. floor + 2) of every pixel along each axis lie in the box.

    The box bounds the exact positions with two pixels to spare on the left
    and three on the right of their floors, so a computed position a few
    ulps on the other side of a whole pixel still keeps its taps inside;
    the clamp of the sampler never changes a tap of a point inside.
    """
    rng = np.random.default_rng(20261122)
    rows = _warping_rows(rng, 16)
    inverses_all = _inverse_array(rows)
    checked = 0
    for size in FP_SIZES:
        k = 400
        centres = np.column_stack((rng.integers(0, FP_WIDTH, k),
                                   rng.integers(0, FP_HEIGHT, k))).astype(np.int64)
        inverses = inverses_all[rng.integers(0, len(rows), k)]
        inside, boxes = pw.warp_footprints(centres, size, inverses, (FP_HEIGHT, FP_WIDTH))
        x, y = pw.bspline5_template_coordinates(centres[inside], size, inverses[inside])
        box = boxes[inside]
        for position, low, high in ((x, box[:, 0], box[:, 2]), (y, box[:, 1], box[:, 3])):
            whole = np.floor(position)
            assert (whole.min(axis=(1, 2)) - 1 >= low).all()
            assert (whole.max(axis=(1, 2)) + 2 <= high).all()
        checked += int(np.count_nonzero(inside))
    assert checked > 1000
    # A rotation by 90 degrees gives A^-1 = ((2^-53, 1), (-1, 2^-53)): the corner
    # position 20 - (10 + 10 * 2^-53) rounds to 9.999999999999998, so its
    # leftmost tap is column 8, the box's edge (the quintic kernel read one
    # pixel beyond it there).
    inverse = np.asarray([product.template_warp_inverse(_rotation(90.0))], dtype=np.float64)
    assert inverse[0, 0, 0] == 2.0 ** -53 and inverse[0, 0, 1] == 1.0
    centre = np.asarray([[20, 48]], dtype=np.int64)
    inside, boxes = pw.warp_footprints(centre, 21, inverse, (FP_HEIGHT, FP_WIDTH))
    x, _ = pw.bspline5_template_coordinates(centre, 21, inverse)
    assert inside[0] and boxes[0, 0] == 8 and np.floor(x).min() - 1 == 8


def test_an_inverse_beyond_the_float64_range_is_outside():
    """det A = 1e-315 gives an infinite A^-1: the product's int() raises, the batch says outside."""
    inverse = product.template_warp_inverse((-1.0, 1.0e-160, -1.0e-155, 0.0))
    assert inverse is not None and math.isinf(inverse[0][0])
    reference = np.zeros((64, 64), np.float32)
    with pytest.raises(OverflowError):
        product.warped_reference_template(reference, (32, 32), 9, inverse)
    with pytest.raises(OverflowError):
        substitute.KeysTemplateWarp()(reference, (32, 32), 9, inverse)
    centres = np.asarray([[32, 32]], dtype=np.int64)
    inverses = np.asarray([inverse], dtype=np.float64)
    inside, boxes = pw.warp_footprints(centres, 9, inverses, (64, 64))
    assert not inside[0] and not boxes.any()
    made = pw.keys_warp_templates(pw.prepare_keys_reference(reference), centres, 9, inverses,
                                  np.ones(1, dtype=bool))
    assert made.codes[0] == pw.WARP_OUTSIDE and not made.templates.any()


# ------------------------------------------------------------------ non-finite pixels

def test_the_nonfinite_table_finds_exactly_the_boxes_with_a_nonfinite_pixel():
    rng = np.random.default_rng(20261123)
    reference = _fp_reference(rng)
    reference[rng.integers(0, FP_HEIGHT, 20), rng.integers(0, FP_WIDTH, 20)] = np.nan
    reference[10, 20] = np.inf
    reference[50, 70] = -np.inf
    reference[60:64, 30:35] = np.nan
    bad = ~np.isfinite(reference)
    table = pw.nonfinite_integral(reference)
    assert table.dtype == np.int32 and table.shape == (FP_HEIGHT + 1, FP_WIDTH + 1)
    assert not table[0].any() and not table[:, 0].any() and table[-1, -1] == np.count_nonzero(bad)
    xs = np.sort(rng.integers(0, FP_WIDTH, (3000, 2)), axis=1)
    ys = np.sort(rng.integers(0, FP_HEIGHT, (3000, 2)), axis=1)
    bad_y, bad_x = np.nonzero(bad)
    boxes = np.vstack((np.column_stack((xs[:, 0], ys[:, 0], xs[:, 1], ys[:, 1])),
                       np.column_stack((bad_x, bad_y, bad_x, bad_y)),
                       [[0, 0, FP_WIDTH - 1, FP_HEIGHT - 1], [0, 0, 0, 0]])).astype(np.int64)
    got = pw.boxes_hold_nonfinite(table, boxes)
    want = np.asarray([bad[y0:y1 + 1, x0:x1 + 1].any() for x0, y0, x1, y1 in boxes.tolist()])
    assert got.dtype == np.bool_ and np.array_equal(got, want)
    assert want.any() and not want.all()
    assert not pw.nonfinite_integral(_fp_reference(rng, np.uint8)).any()
    for wrong in ([[0, 0, FP_WIDTH, 3]], [[-1, 0, 3, 3]], [[5, 0, 4, 3]], [[0, 5, 3, 4]]):
        with pytest.raises(ValueError, match="inside"):
            pw.boxes_hold_nonfinite(table, np.asarray(wrong, dtype=np.int64))
    with pytest.raises(ValueError, match="int32"):
        pw.boxes_hold_nonfinite(table.astype(np.int64), boxes)
    with pytest.raises(ValueError, match="integer"):
        pw.boxes_hold_nonfinite(table, boxes.astype(np.float64))
    with pytest.raises(ValueError, match="2-D"):
        pw.nonfinite_integral(np.zeros((2, 3, 4), np.float32))


def test_a_box_with_a_nonfinite_pixel_gives_nan_and_its_neighbour_never_reads_it():
    rng = np.random.default_rng(20261124)
    reference = _fp_reference(rng)
    reference[40, 60] = np.nan
    prepared = pw.prepare_keys_reference(reference)
    inverses, warp = pw.warp_inverses(np.asarray([_rotation(10.0)] * 2))
    size = 9
    _, boxes = pw.warp_footprints(np.asarray([[60, 40]], dtype=np.int64), size, inverses[:1],
                                  reference.shape)
    # Shifting the centre by whole pixels shifts the box by as much: this box
    # starts one pixel right of the NaN.
    centres = np.asarray([[60, 40], [60 + 61 - int(boxes[0, 0]), 40]], dtype=np.int64)
    made = pw.keys_warp_templates(prepared, centres, size, inverses, warp)
    assert made.codes.tolist() == [pw.WARP_APPLIED, pw.WARP_APPLIED]
    assert made.nonfinite.tolist() == [True, False] and made.croppable.tolist() == [False, True]
    assert np.isnan(made.templates[0]).all() and not made.flat[0]
    assert np.isfinite(made.templates[1]).all()
    # The finite neighbour reads no fill: any finite value in the NaN's place
    # gives the same template, the median fill included.
    for value in (0.0, 255.0, float(np.nanmedian(reference))):
        image = reference.copy()
        image[40, 60] = value
        again = pw.keys_warp_templates(pw.prepare_keys_reference(image), centres[1:], size,
                                       inverses[1:], warp[1:])
        assert again.templates.tobytes() == made.templates[1:].tobytes(), value


# ------------------------------------------------------------------ the float64 image

@pytest.mark.parametrize("case", ["float32", "uint8", "nonfinite", "all_nonfinite", "small"])
def test_the_image_is_the_median_filled_float64_reference(case):
    rng = np.random.default_rng(20261125)
    if case == "uint8":
        reference = _fp_reference(rng, np.uint8)
    elif case == "small":
        reference = _fp_reference(rng, np.float32, (7, 9))
        reference[3, 4] = np.nan
    else:
        reference = _fp_reference(rng)
    if case == "nonfinite":
        reference[rng.integers(0, FP_HEIGHT, 30), rng.integers(0, FP_WIDTH, 30)] = np.nan
        reference[5, 6], reference[7, 8] = np.inf, -np.inf
        reference[0:3, 0:50] = 250.0  # the median and the mean of the finite pixels differ
    if case == "all_nonfinite":
        reference[...] = np.nan
    prepared = pw.prepare_keys_reference(reference)
    image64 = np.asarray(reference, dtype=np.float32).astype(np.float64)
    finite = np.isfinite(image64)
    filled = image64.copy()
    if not finite.all():
        fill = float(np.median(image64[finite])) if finite.any() else 0.0
        filled[~finite] = fill
        if case == "nonfinite":
            assert fill != float(np.mean(image64[finite]))
    assert prepared.image.dtype == np.float64 and prepared.image.shape == reference.shape
    assert prepared.image.flags.c_contiguous
    assert prepared.image.tobytes() == filled.tobytes()
    assert prepared.shape == reference.shape
    assert prepared.nonfinite_table[-1, -1] == np.count_nonzero(~finite)
    assert not prepared.image.flags.writeable and not prepared.nonfinite_table.flags.writeable
    if case == "all_nonfinite":
        assert not prepared.image.any()


@pytest.mark.parametrize("dtype", [np.float32, np.uint8])
def test_stage_templates_are_sample_keys_templates_where_applied(dtype):
    rng = np.random.default_rng(20261126 if dtype == np.float32 else 20261127)
    reference = _fp_reference(rng, dtype)
    prepared = pw.prepare_keys_reference(reference)
    rows = _warping_rows(rng, 12)
    checked = 0
    for size in (5, 9, 17, 25, 33, 41):
        k = 160
        centres = np.column_stack((rng.integers(0, FP_WIDTH, k),
                                   rng.integers(0, FP_HEIGHT, k))).astype(np.int64)
        inverses = _inverse_array([rows[i] for i in rng.integers(0, len(rows), k)])
        made = pw.keys_warp_templates(prepared, centres, size, inverses, np.ones(k, dtype=bool))
        assert made.templates.dtype == np.float32 and made.templates.shape == (k, size, size)
        applied = np.flatnonzero(made.codes == pw.WARP_APPLIED)
        assert not made.nonfinite.any() and not made.flat.any()
        sampled = pw.sample_keys_templates(prepared.image, centres[applied], size, inverses[applied])
        assert made.templates[applied].tobytes() == sampled.tobytes(), size
        assert not made.templates[made.codes != pw.WARP_APPLIED].any()
        checked += len(applied)
    assert checked > 300


def _python_coordinates(centres, size, inverses):
    """The documented positions written out with Python floats, one operation at a time."""
    half = size // 2
    xs = np.empty((len(centres), size, size))
    ys = np.empty((len(centres), size, size))
    for j in range(len(centres)):
        cx, cy = float(centres[j][0]), float(centres[j][1])
        b11, b12 = float(inverses[j][0][0]), float(inverses[j][0][1])
        b21, b22 = float(inverses[j][1][0]), float(inverses[j][1][1])
        for r in range(size):
            for c in range(size):
                dx, dy = float(c - half), float(r - half)
                xs[j, r, c] = cx + ((b11 * dx) + (b12 * dy))
                ys[j, r, c] = cy + ((b21 * dx) + (b22 * dy))
    return xs, ys


def test_coordinates_follow_the_documented_operation_order():
    rng = np.random.default_rng(20261128)
    rows = _warping_rows(rng, 6)
    other_order_differs = 0
    for size in (5, 17, 33):
        k = 24
        centres = np.column_stack((rng.integers(0, 400, k), rng.integers(0, 300, k))).astype(np.int64)
        inverses = _inverse_array([rows[i] for i in rng.integers(0, len(rows), k)])
        x, y = pw.bspline5_template_coordinates(centres, size, inverses)
        want_x, want_y = _python_coordinates(centres, size, inverses)
        assert x.dtype == np.float64 and x.shape == (k, size, size)
        assert x.tobytes() == want_x.tobytes() and y.tobytes() == want_y.tobytes()
        # Another order of the same sum changes some bits, so the check above fixes the order.
        offsets = np.arange(size, dtype=np.float64) - size // 2
        regrouped = ((centres[:, 0].astype(np.float64)[:, None, None]
                      + inverses[:, 0, 0][:, None, None] * offsets[None, None, :])
                     + inverses[:, 0, 1][:, None, None] * offsets[None, :, None])
        other_order_differs += int(np.count_nonzero(regrouped != x))
    assert other_order_differs > 0


@pytest.mark.parametrize("value", [0.0, 255.0, 0.3])
def test_a_constant_reference_gives_exactly_constant_flat_templates(value):
    reference = np.full((64, 72), value, dtype=np.float32)
    prepared = pw.prepare_keys_reference(reference)
    centres = np.asarray([[36, 32], [30, 30], [40, 34]], dtype=np.int64)
    inverses, warp = pw.warp_inverses(np.asarray([_rotation(40.0), (0.05, 0.0, 0.0, 0.0),
                                                  (0.0, 0.05, 0.0, 0.0)]))
    for size in (9, 17):
        made = pw.keys_warp_templates(prepared, centres, size, inverses, warp)
        assert (made.codes == pw.WARP_APPLIED).all()
        assert (made.templates == np.float32(value)).all() and made.flat.all()


def test_a_point_without_a_warp_keeps_its_plain_template():
    rng = np.random.default_rng(20261129)
    prepared = pw.prepare_keys_reference(_fp_reference(rng))
    inverses, warp = pw.warp_inverses(np.asarray([(0.0, 0.0, 0.0, 0.0), _rotation(20.0),
                                                  _rotation(20.0)]))
    centres = np.asarray([[56, 48], [56, 48], [1, 1]], dtype=np.int64)
    made = pw.keys_warp_templates(prepared, centres, 17, inverses, warp)
    assert made.codes.tolist() == [pw.WARP_PLAIN, pw.WARP_APPLIED, pw.WARP_OUTSIDE]
    assert not made.templates[[0, 2]].any() and made.templates[1].any()
    assert made.applied.tolist() == [False, True, False]
    assert made.applied_count == 1 and made.outside_count == 1
    assert made.croppable.tolist() == [False, True, False]


# ------------------------------------------------------------------ crops

def test_a_template_cut_from_a_larger_one_is_the_template_of_that_size():
    rng = np.random.default_rng(20261130)
    reference = _fp_reference(rng)
    reference[48, 56] = np.nan
    reference[rng.integers(0, FP_HEIGHT, 3), rng.integers(0, FP_WIDTH, 3)] = np.nan
    prepared = pw.prepare_keys_reference(reference)
    rows = _warping_rows(rng, 10)
    k = 600
    centres = np.column_stack((rng.integers(0, FP_WIDTH, k),
                               rng.integers(0, FP_HEIGHT, k))).astype(np.int64)
    inverses = _inverse_array([rows[i] for i in rng.integers(0, len(rows), k)])
    warp = np.ones(k, dtype=bool)
    big = pw.keys_warp_templates(prepared, centres, 33, inverses, warp)
    ok = big.croppable
    assert ok.any()
    outside_then_inside = nonfinite_then_finite = False
    for size in (31, 29, 25, 21, 17, 13, 9, 5):
        small = pw.keys_warp_templates(prepared, centres, size, inverses, warp)
        assert (small.codes[ok] == pw.WARP_APPLIED).all() and not small.nonfinite[ok].any()
        cut = pw.crop_templates(big.templates, size)
        assert cut.dtype == np.float32 and cut.shape == (k, size, size) and cut.flags.c_contiguous
        assert cut[ok].tobytes() == small.templates[ok].tobytes(), size
        assert np.array_equal(small.flat[ok], pw.templates_are_flat(cut[ok]))
        # Points that cannot be cut at 33 are still made at the smaller size.
        outside_then_inside |= bool(np.any((big.codes == pw.WARP_OUTSIDE) & small.applied))
        nonfinite_then_finite |= bool(np.any(big.nonfinite & small.croppable))
    assert outside_then_inside and nonfinite_then_finite
    assert pw.crop_templates(big.templates, 33).tobytes() == big.templates.tobytes()


@pytest.mark.parametrize("templates, size", [
    (np.zeros((2, 9, 9), np.float32), 11),
    (np.zeros((2, 9, 9), np.float32), 4),
    (np.zeros((2, 8, 8), np.float32), 5),
    (np.zeros((2, 9, 7), np.float32), 5),
    (np.zeros((9, 9), np.float32), 5),
])
def test_crop_rejects_what_it_cannot_cut(templates, size):
    with pytest.raises(ValueError):
        pw.crop_templates(templates, size)


# ------------------------------------------------------------------ the CPU substitute

def test_substitute_weights_and_constants_are_the_worker_ones_bit_for_bit():
    for name in ("KEYS_A", "KEYS_5A", "KEYS_8A", "KEYS_4A", "KEYS_A_PLUS_2", "KEYS_A_PLUS_3"):
        assert getattr(substitute, name) == getattr(pw, name), name
    t = np.concatenate((np.asarray([0.0, 0.25, 0.5, 0.75, 1.0 - 2.0 ** -53, 2.0 ** -40]),
                        np.arange(32) / 32.0,
                        np.random.default_rng(20261330).uniform(0.0, 1.0, 20000)))
    assert substitute.keys_weights(t).tobytes() == pw.keys_weights(t).tobytes()
    assert substitute.keys_weights(0.25).tobytes() == pw.keys_weights(0.25).tobytes()


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_substitute_follows_the_product_footprint_and_the_worker_reference(dtype):
    rng = np.random.default_rng(20261131 if dtype == np.uint8 else 20261132)
    reference = _fp_reference(rng, dtype)
    if dtype == np.float32:
        reference[rng.integers(0, FP_HEIGHT, 5), rng.integers(0, FP_WIDTH, 5)] = np.nan
        reference[30, 40] = np.inf
    warp = substitute.KeysTemplateWarp()
    prepared = pw.prepare_keys_reference(reference)
    rows = _warping_rows(rng, 6)
    centres = _fp_centres(rng, 20)
    expected = {"templates_returned": 0, "none_returned": 0}
    nan_templates = 0
    for size in FP_SIZES:
        cc, ii, index = _pairs(centres, rows)
        worker = pw.keys_warp_templates(prepared, cc, size, ii, np.ones(len(cc), dtype=bool))
        for j in range(len(cc)):
            inverse = product.template_warp_inverse(rows[index[j]])
            centre = (int(cc[j, 0]), int(cc[j, 1]))
            want = product.warped_reference_template(reference, centre, size, inverse)
            got = warp(reference, centre, size, inverse)
            assert (got is None) == (want is None), (size, centre, rows[index[j]])
            if got is None:
                assert worker.codes[j] == pw.WARP_OUTSIDE
                expected["none_returned"] += 1
                continue
            expected["templates_returned"] += 1
            assert worker.codes[j] == pw.WARP_APPLIED
            assert got.dtype == np.float32 and got.shape == (size, size)
            if worker.nonfinite[j]:
                assert (_u32(got) == NAN_BITS).all()
                nan_templates += 1
            assert _u32(got).tobytes() == _u32(worker.templates[j]).tobytes(), (
                size, centre, rows[index[j]])
    assert warp.counts() == expected
    assert warp.reference_builds == 1
    assert expected["templates_returned"] > 1000 and expected["none_returned"] > 500
    assert (nan_templates > 0) == (dtype == np.float32)


# Starts of each kind (du/dx, du/dy, dv/dx, dv/dy); every one warps.
SUBSTITUTE_KINDS = {
    "rotation": [_rotation(25.0), _rotation(-40.0), _rotation(137.0)],
    "stretch": [(0.06, 0.0, 0.0, -0.04), (-0.05, 0.0, 0.0, 0.08), _stretch(1.12, 0.91, 0.3)],
    "shear": [(0.0, 0.05, 0.0, 0.0), (0.0, 0.0, -0.07, 0.0), (0.0, 0.12, 0.09, 0.0)],
    "quarter": [_rotation(90.0), _rotation(-90.0), (-1.0, -1.0, 1.0, -1.0)],
    "small": [(0.004, -0.001, 0.002, -0.003), (-0.013, 0.008, 0.011, 0.006),
              (1e-300, 0.0, 0.0, 0.0)],
}
# Interior points and points near each edge (some footprints leave the image).
SUBSTITUTE_CENTRES = [(72, 64), (40, 30), (100, 96), (60, 90), (110, 40),
                      (2, 64), (WIDTH - 3, 64), (72, 1), (72, HEIGHT - 2), (0, 0),
                      (14, 64), (WIDTH - 15, 64), (72, 14), (72, HEIGHT - 15)]


@pytest.mark.parametrize("kind", sorted(SUBSTITUTE_KINDS))
def test_substitute_templates_are_the_worker_keys_reference_bit_for_bit(kind):
    """KeysTemplateWarp and keys_warp_templates: the same decision and the same float32 bits.

    At the subset sizes 5 to 41, for each start of the kind, at interior
    points and near the edges: None exactly where the worker's footprint is
    outside (and the product returns None); elsewhere the worker's template
    bit for bit. A non-finite pixel in the box of the centre point gives NaN
    in every pixel on both sides; one pixel beyond each side of the box
    leaves the template unchanged. The counts follow every call.
    """
    rng = np.random.default_rng(20261331 + sorted(SUBSTITUTE_KINDS).index(kind))
    base = _speckle(rng)
    starts = [product.template_warp_inverse(row) for row in SUBSTITUTE_KINDS[kind]]
    assert all(inverse is not None for inverse in starts)
    prepared = pw.prepare_keys_reference(base)
    centres = np.asarray(SUBSTITUTE_CENTRES, dtype=np.int64)
    warp = substitute.KeysTemplateWarp()
    special = substitute.KeysTemplateWarp()   # the images with a non-finite pixel
    expected = {"templates_returned": 0, "none_returned": 0}
    special_calls = 0
    seen = dict(applied=0, outside=0, nan=0, beside=0)
    for size in SIZES:
        for inverse in starts:
            inverses = np.repeat(np.asarray([inverse], dtype=np.float64), len(centres), axis=0)
            stage = pw.keys_warp_templates(prepared, centres, size, inverses,
                                           np.ones(len(centres), dtype=bool))
            for j, (cx, cy) in enumerate(centres.tolist()):
                got = warp(base, (cx, cy), size, inverse)
                cpu = product.warped_reference_template(base, (cx, cy), size, inverse)
                assert (got is None) == (cpu is None) == (stage.codes[j] == pw.WARP_OUTSIDE), (
                    size, (cx, cy), inverse)
                if got is None:
                    expected["none_returned"] += 1
                    seen["outside"] += 1
                    continue
                expected["templates_returned"] += 1
                seen["applied"] += 1
                assert got.dtype == np.float32 and got.shape == (size, size)
                assert np.isfinite(got).all()
                assert _u32(got).tobytes() == _u32(stage.templates[j]).tobytes(), (
                    size, (cx, cy), inverse)
            # The centre point (72, 64): a non-finite pixel in its box, then beside it.
            centre = centres[:1]
            inside, boxes = pw.warp_footprints(centre, size, inverses[:1], base.shape)
            if not inside[0]:
                continue
            x0, y0, x1, y1 = (int(v) for v in boxes[0])
            mid_x, mid_y = (x0 + x1) // 2, (y0 + y1) // 2
            for (row, col), value in zip(((y0, x0), (mid_y, x1), (y1, mid_x)),
                                         (np.nan, np.inf, -np.inf)):
                image = base.copy()
                image[row, col] = value
                ours = pw.keys_warp_templates(pw.prepare_keys_reference(image), centre, size,
                                              inverses[:1], np.ones(1, dtype=bool))
                got = special(image, (72, 64), size, inverse)
                special_calls += 1
                assert ours.nonfinite[0] and (_u32(ours.templates[0]) == NAN_BITS).all()
                assert _u32(got).tobytes() == _u32(ours.templates[0]).tobytes(), (size, row, col)
                seen["nan"] += 1
            for row, col in ((mid_y, x0 - 1), (mid_y, x1 + 1), (y0 - 1, mid_x), (y1 + 1, mid_x)):
                if not (0 <= row < base.shape[0] and 0 <= col < base.shape[1]):
                    continue
                image = base.copy()
                image[row, col] = np.nan
                got = special(image, (72, 64), size, inverse)
                special_calls += 1
                assert np.isfinite(got).all()
                assert _u32(got).tobytes() == _u32(stage.templates[0]).tobytes(), (size, row, col)
                seen["beside"] += 1
    assert warp.counts() == expected
    assert warp.reference_builds == 1
    # Every image of the non-finite cases differs from the one before it.
    assert special.counts() == {"templates_returned": special_calls, "none_returned": 0}
    assert special.reference_builds == special_calls
    assert all(count > 0 for count in seen.values()), seen


def test_substitute_makes_the_float64_image_once_per_reference():
    rng = np.random.default_rng(20261133)
    reference = _fp_reference(rng)
    inverse = product.template_warp_inverse(_rotation(20.0))
    warp = substitute.KeysTemplateWarp()
    first = warp(reference, (56, 48), 17, inverse)
    for _ in range(5):
        assert warp(reference, (50, 40), 9, inverse) is not None
    assert warp.reference_builds == 1
    # Another array with the same values reuses the image.
    assert warp(reference.copy(), (56, 48), 17, inverse).tobytes() == first.tobytes()
    assert warp.reference_builds == 1
    changed = reference.copy()
    changed[48, 56] += 10.0
    assert warp(changed, (56, 48), 17, inverse).tobytes() != first.tobytes()
    assert warp.reference_builds == 2
    assert warp(reference, (56, 48), 17, inverse).tobytes() == first.tobytes()
    assert warp.reference_builds == 3
    assert warp.counts() == {"templates_returned": 9, "none_returned": 0}
    # A footprint outside the image returns None before any image is made.
    fresh = substitute.KeysTemplateWarp()
    assert fresh(reference, (0, 0), 17, inverse) is None
    assert fresh.reference_builds == 0
    assert fresh.counts() == {"templates_returned": 0, "none_returned": 1}


def test_substitute_gives_the_same_templates_and_counts_in_threads():
    rng = np.random.default_rng(20261134)
    reference = _fp_reference(rng)
    rows = _warping_rows(rng, 6)
    tasks = [((int(x), int(y)), int(size), product.template_warp_inverse(rows[int(i)]))
             for x, y, size, i in zip(rng.integers(0, FP_WIDTH, 400), rng.integers(0, FP_HEIGHT, 400),
                                      rng.choice(FP_SIZES, 400), rng.integers(0, len(rows), 400))]
    serial = substitute.KeysTemplateWarp()
    expected = [serial(reference, *task) for task in tasks]
    threaded = substitute.KeysTemplateWarp()
    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(pool.map(lambda task: threaded(reference, *task), tasks))
    for want, made in zip(expected, got):
        assert (want is None) == (made is None)
        if want is not None:
            assert made.tobytes() == want.tobytes()
    assert threaded.counts() == serial.counts()
    assert min(serial.counts().values()) > 20
    assert threaded.reference_builds == 1


def test_counter_counts_the_product_function_without_changing_it():
    rng = np.random.default_rng(20261135)
    reference = _fp_reference(rng, np.uint8)
    rows = _warping_rows(rng, 4)
    counted = substitute.TemplateWarpCounter(product.warped_reference_template)
    returned = nones = 0
    for centre in _fp_centres(rng, 10):
        for row in rows:
            inverse = product.template_warp_inverse(row)
            want = product.warped_reference_template(reference, centre, 17, inverse)
            got = counted(reference, centre, 17, inverse)
            assert (got is None) == (want is None)
            if want is None:
                nones += 1
            else:
                returned += 1
                assert got.tobytes() == want.tobytes()
    assert counted.counts() == {"templates_returned": returned, "none_returned": nones}
    assert returned and nones


def test_substitution_reaches_match_seeded_subset_and_is_undone():
    rng = np.random.default_rng(20261136)
    reference = _fp_reference(rng)
    original = product.warped_reference_template
    arguments = dict(subset_size=17, search_radius=4, capture_radius=8, subpixel_method="parabola",
                     subpixel_offset=lambda surface, x, y, method: (0.0, 0.0),
                     template_gradient=_rotation(3.0))
    warp = substitute.KeysTemplateWarp()
    with substitute.substitute_template_warp(warp) as active:
        assert active is warp and product.warped_reference_template is warp
        product.match_seeded_subset(reference, reference.copy(), (56, 48), (0.0, 0.0), **arguments)
    assert product.warped_reference_template is original
    assert warp.counts() == {"templates_returned": 1, "none_returned": 0}
    with pytest.raises(RuntimeError, match="inside"):
        with substitute.substitute_template_warp(warp):
            raise RuntimeError("inside")
    assert product.warped_reference_template is original


# ------------------------------------------------------------------ module contracts

def test_the_keys_functions_use_neither_opencv_nor_cupy():
    tree = ast.parse(WORKER_PATH.read_text(encoding="utf-8"))
    defined = {node.name: node for node in tree.body
               if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    for name in KEYS_NAMES:
        names = {node.id for node in ast.walk(defined[name]) if isinstance(node, ast.Name)}
        attributes = {node.attr for node in ast.walk(defined[name]) if isinstance(node, ast.Attribute)}
        assert not names & {"cv2", "cupy", "cp", "warped_reference_template",
                            "warp_reference_templates"}, name
        assert not attributes & {"bspline5_sample", "bspline5_prefilter", "coefficients"}, name


def test_substitute_module_imports_and_line_endings():
    source = SUBSTITUTE_PATH.read_bytes()
    # A checkout holds LF, or CRLF where Git converts line endings; either is
    # fine, but the file must not mix them or hold a bare CR.
    bare = source.replace(b"\r\n", b"")
    assert b"\r" not in bare
    assert not (b"\r\n" in source and b"\n" in bare)
    tree = ast.parse(source.decode("utf-8"))
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            top.add(node.module.split(".")[0])
    assert top <= {"__future__", "contextlib", "hashlib", "math", "threading", "numpy"}
    nested = [ast.unparse(node) for node in ast.walk(tree)
              if isinstance(node, (ast.Import, ast.ImportFrom)) and node not in tree.body]
    # The product is imported only when its function is substituted.
    assert nested == ["from src.core import progressive_dic"]
    assert sorted(substitute.__all__) == ["KeysTemplateWarp", "TemplateWarpCounter",
                                          "keys_weights", "substitute_template_warp"]


def _valid_batch():
    prepared = pw.prepare_keys_reference(np.zeros((40, 40), np.float32))
    centres = np.asarray([[20, 20], [21, 19]], dtype=np.int64)
    inverses, warp = pw.warp_inverses(np.asarray([[0.01, 0.0, 0.0, 0.01], [0.0, 0.0, 0.0, 0.0]]))
    return dict(prepared=prepared, centers=centres, subset_size=9, inverses=inverses, warp=warp)


@pytest.mark.parametrize("changes, message", [
    (dict(subset_size=8), "odd"),
    (dict(subset_size=True), "odd"),
    (dict(subset_size=9.0), "odd"),
    (dict(prepared=np.zeros((40, 40))), "prepare_keys_reference"),
    (dict(centers=np.asarray([[20.0, 20.0], [21.0, 19.0]])), "integer"),
    (dict(centers=np.asarray([20, 20], dtype=np.int64)), "integer"),
    (dict(inverses=np.zeros((2, 2, 2), np.float32)), "float64"),
    (dict(inverses=np.zeros((3, 2, 2))), "float64"),
    (dict(warp=np.asarray([1, 0])), "boolean"),
    (dict(warp=np.asarray([True])), "boolean"),
])
def test_keys_batch_rejects_malformed_arguments(changes, message):
    arguments = {**_valid_batch(), **changes}
    with pytest.raises(ValueError, match=message):
        pw.keys_warp_templates(arguments["prepared"], arguments["centers"], arguments["subset_size"],
                               arguments["inverses"], arguments["warp"])


def test_empty_keys_batch():
    prepared = pw.prepare_keys_reference(np.zeros((20, 20), np.float32))
    none = np.zeros((0, 2), np.int64)
    made = pw.keys_warp_templates(prepared, none, 5, np.zeros((0, 2, 2)), np.zeros(0, bool))
    assert made.codes.shape == (0,) and made.templates.shape == (0, 5, 5)
    assert made.nonfinite.shape == (0,) and made.flat.shape == (0,)
    assert made.applied_count == made.outside_count == 0
    inside, boxes = pw.warp_footprints(none, 5, np.zeros((0, 2, 2)), (20, 20))
    assert inside.shape == (0,) and boxes.shape == (0, 4)
    assert pw.sample_keys_templates(prepared.image, none, 5, np.zeros((0, 2, 2))).shape == (0, 5, 5)
    assert pw.boxes_hold_nonfinite(prepared.nonfinite_table, np.zeros((0, 4), np.int64)).shape == (0,)
    with pytest.raises(ValueError, match="2-D"):
        pw.prepare_keys_reference(np.zeros((2, 20, 20), np.float32))
