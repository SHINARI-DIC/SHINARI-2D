"""The GPU worker's quadratic IC-GN, checked without a GPU.

The worker's NumPy reference (``icgn_reference``, the arithmetic the CUDA
kernels transcribe) must reproduce the product CPU's quadratic IC-GN
(``OpenCVBackend._icgn_refine_quadratic`` and the engine paths that use it):
one refinement, the fixed-reference frame with the neighbour-seeded retry,
the carry-over route emulated with OpenCV and the NumPy reference, and the
stateful rows of the fixed, sequential and adaptive references. The wire
(``shape`` key, twelve-value starts, 20-column rows), the provider checks and
the capability keys are also checked here.

Tolerances, fixed before these tests were first run (the affine tests'
values; none is wider):

* accepted sets: equal;
* displacements stored as float32 (product rounding): at most
  2 * spacing(float32(256)) apart and more than 98 % bit-identical;
* displacement gradients: 1e-10; second derivatives: 1e-10 / h (h = subset
  half width in px), the gradient tolerance applied to h times the second
  derivative, which is the change of the gradient from the subset centre to
  its edge;
* ZNCC: 1e-6;
* the emulated carry-over route: 1e-6 for displacements, gradients and the
  ZNCC-free warp columns as in tests/test_gpu_carryover.py, and 1e-6 / h for
  the second derivatives.

The differences come from the inverses (Gauss-Jordan in the worker, LAPACK
on the CPU) and from summation order; the reference documents both. The
CPU's quadratic refinement returns NumPy float64, as the affine one does, so
the engine stores the float32 rounding of the float64 displacement.
"""
from __future__ import annotations

import copy
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.ndimage import map_coordinates, spline_filter

from src.core import dic_engine
from src.core import gpu_execution as ge
from src.core.dic_engine import (
    DICEngine, DICParameters, OpenCVBackend, _quadratic_warp_matrix, shift_quadratic_warp,
)
from src.gpu import provider as provider_module
from src.gpu import worker_client as client_module
from src.gpu_worker.shinari_gpu_zncc import icgn_reference as ir
from src.gpu_worker.shinari_gpu_zncc import stateful_protocol as protocol
from src.gpu_worker.shinari_gpu_zncc import worker as worker_module
from src.gpu_worker.shinari_gpu_zncc.contracts import CompactZNCCResult, ZNCCGeometry
from src.gpu_worker.shinari_gpu_zncc.cpu_backend import OpenCVCPUZNCCMatcher
from src.gpu_worker.shinari_gpu_zncc.execution import NumpyICGNSession
from src.gpu_worker.shinari_gpu_zncc.stateful_backend import StatefulZNCCSession
from tests.test_gpu_carryover import (  # noqa: F401 - the autouse fixture is used
    _EmulatedProvider, _EmulatedSession, _SeededMatcher, _Store, _cpu_patch_pairs,
    _texture,
)

FLOAT32_STEP = 2.0 * float(np.spacing(np.float32(256.0)))
GRADIENT_TOL = 1e-10
ZNCC_TOL = 1e-6
SECOND = (4.0e-4, -2.0e-4, 3.0e-4, -3.0e-4, 2.0e-4, -4.0e-4)


def _speckle(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = cv2.GaussianBlur(rng.normal(115.0, 34.0, (size, size)), (0, 0), 0.8)
    return np.clip(np.rint(raw), 0, 255).astype(np.uint8)


def _curved(image: np.ndarray, shift, second) -> np.ndarray:
    """``image`` moved by ``shift`` plus a quadratic field about the image centre."""
    h, w = image.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    c = (w - 1) / 2.0
    x, y = xx.copy(), yy.copy()
    for _ in range(50):
        dx, dy = x - c, y - c
        u = shift[0] + .5 * second[0] * dx * dx + second[1] * dx * dy + .5 * second[2] * dy * dy
        v = shift[1] + .5 * second[3] * dx * dx + second[4] * dx * dy + .5 * second[5] * dy * dy
        x, y = xx - u, yy - v
    coefficients = spline_filter(image.astype(np.float64), order=5, mode="mirror")
    out = map_coordinates(coefficients, (y, x), order=5, mode="mirror", prefilter=False)
    if image.dtype == np.uint8:
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out.astype(image.dtype)


# --------------------------------------------------------------- algebra

def test_quadratic_helpers_match_the_cpu_operation_by_operation():
    rng = np.random.default_rng(4)
    q = rng.normal(0, [0.4, 0.02, 0.02, 1e-3, 1e-3, 1e-3, 0.4, 0.02, 0.02, 1e-3, 1e-3, 1e-3],
                   (30, 12))
    matrices = ir.quadratic_increment_matrix(q)
    for row, matrix in zip(q, matrices):
        expected = _quadratic_warp_matrix(row)
        assert matrix.tobytes() == expected.tobytes()
    # Composition: rows 3 and 4 of M(q) M(dq)^-1, read back as the CPU does.
    dq = rng.normal(0, [0.1, 5e-3, 5e-3, 2e-4, 2e-4, 2e-4, 0.1, 5e-3, 5e-3, 2e-4, 2e-4, 2e-4],
                    (30, 12))
    inverse, singular = ir._gauss_jordan_inverse(ir.quadratic_increment_matrix(dq), gate=())
    assert not singular.any()
    composed = ir.compose_quadratic(q, inverse)
    for k in range(30):
        full = _quadratic_warp_matrix(q[k]) @ np.linalg.inv(_quadratic_warp_matrix(dq[k]))
        expected = np.array([full[3, 5], full[3, 3] - 1.0, full[3, 4], 2 * full[3, 0], full[3, 1],
                             2 * full[3, 2], full[4, 5], full[4, 3], full[4, 4] - 1.0,
                             2 * full[4, 0], full[4, 1], 2 * full[4, 2]])
        np.testing.assert_allclose(composed[k], expected, rtol=1e-12, atol=1e-15)
    # The neighbour prediction is the CPU's shift_quadratic_warp, bit for bit.
    p = rng.normal(0, [0.3, 0.01, 0.01, 0.3, 0.01, 0.01, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3], (20, 12))
    u, v = rng.normal(0, 2, 20), rng.normal(0, 2, 20)
    dx = rng.choice([-8.0, 0.0, 8.0], 20)
    dy = rng.choice([-8.0, 0.0, 8.0], 20)
    u_pred, v_pred, rest = ir.shift_quadratic_prediction(u, v, p, dx, dy)
    for k in range(20):
        warp = (u[k], v[k], p[k, 1], p[k, 2], p[k, 4], p[k, 5], *p[k, 6:12])
        expected = shift_quadratic_warp(warp, float(dx[k]), float(dy[k]))
        got = (u_pred[k], v_pred[k], *rest[k])
        assert got == expected


def test_gauss_jordan_generalizes_without_changing_the_affine_rule():
    rng = np.random.default_rng(11)
    for k, gate in ((6, (0, 3)), (12, (0, 6))):
        a = rng.normal(size=(40, k, k))
        h = np.einsum("nij,nkj->nik", a, a) + 1e-3 * np.eye(k)
        inv, singular = ir._gauss_jordan_inverse(h)
        assert not singular.any()
        np.testing.assert_allclose(inv, np.linalg.inv(h), rtol=1e-8, atol=1e-8)
        for index in gate:
            damaged = h.copy()
            damaged[1, index, index] = 1e-9
            _, singular = ir._gauss_jordan_inverse(damaged)
            assert singular[1] and not singular[0] and not singular[2:].any()
    # The increment matrix has no SSSIG gate: a zero translation entry is fine.
    eye = np.tile(np.eye(6), (2, 1, 1))
    eye[0, 0, 0] = 1e-9
    _, singular = ir._gauss_jordan_inverse(eye, gate=())
    assert not singular.any()
    assert ir._gauss_jordan_inverse(np.zeros((0, 12, 12)))[0].shape == (0, 12, 12)


def test_settings_and_precomp_carry_the_shape():
    assert ir.ICGNSettings().shape == "affine"
    assert ir.p_width("affine") == 6 and ir.p_width("quadratic") == 12
    with pytest.raises(ValueError, match="shape"):
        ir.ICGNSettings(shape="cubic")
    image = _speckle(64, 3).astype(np.float64)
    pre = ir.prepare_reference(image, np.array([32]), np.array([32]), 21, shape="quadratic")
    assert pre.shape == "quadratic" and pre.hinv.shape == (1, 12, 12) and pre.usable.all()
    affine = ir.prepare_reference(image, np.array([32]), np.array([32]), 21)
    with pytest.raises(ValueError, match="shape"):
        ir.refine_batch(ir.prepare_current(image, "bspline5"), image.shape,
                        ir.ICGNSettings(shape="quadratic"), affine, np.array([0]),
                        np.array([32.]), np.array([32.]), np.zeros((1, 12)), np.ones(1, bool))
    flat = np.full((64, 64), 7.0)
    singular = ir.prepare_reference(flat, np.array([32, 2]), np.array([32, 32]), 15, shape="quadratic")
    assert singular.status.tolist() == [ir.STATUS_REFERENCE_SINGULAR, ir.STATUS_REFERENCE_OUT_OF_BOUNDS]
    session = NumpyICGNSession(image, np.array([32]), np.array([32]), 21,
                               ir.ICGNSettings(shape="quadratic"))
    assert session.algorithm == "numpy-reference-quadratic-icgn-fp64"
    assert session.precomp.shape == "quadratic"


# ---------------------------------------------------------- one refinement

@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
@pytest.mark.parametrize("inverse", ["gauss_jordan", "lapack"])
def test_refine_batch_reproduces_the_cpu_quadratic_refinement(interp, inverse):
    reference = _speckle(128, 7).astype(np.float64)
    current = _curved(reference, (0.37, -0.21), SECOND)
    subset, half = 21, 10
    points = np.array([(x, y) for y in range(14, 116, 6) for x in range(14, 116, 6)], dtype=np.int64)
    pre = ir.prepare_reference(reference, points[:, 0], points[:, 1], subset,
                               inverse=inverse, shape="quadratic")
    settings = ir.ICGNSettings(interpolation=interp, shape="quadratic", max_iter=20, conv_tol=1e-2)
    prepared = ir.prepare_current(current, interp)
    rng = np.random.default_rng(1)
    n = len(points)
    start = np.zeros((n, 12))
    start[n // 2:, [1, 2, 4, 5]] = rng.normal(0, 3e-3, (n - n // 2, 4))
    start[n // 2:, 6:12] = rng.normal(0, 3e-4, (n - n // 2, 6))
    result = ir.refine_batch(prepared, current.shape, settings, pre, np.arange(n),
                             points[:, 0].astype(float), points[:, 1].astype(float), start,
                             np.ones(n, bool))
    coefficients = OpenCVBackend._icgn_prepare_frame(current, interp)
    accepted = ir.accepted_mask(result.status)
    assert accepted.sum() > 0.9 * n
    cpu_ok = np.zeros(n, bool)
    cpu_p = np.full((n, 12), np.nan)
    cpu_z = np.full(n, np.nan)
    for i, (x, y) in enumerate(points):
        precomp = OpenCVBackend._icgn_precompute_at(reference, int(x), int(y), subset, "quadratic")
        quad = []
        u, v, ux, uy, vx, vy, z, ok = OpenCVBackend._icgn_refine(
            precomp, coefficients, float(x), float(y), tuple(start[i]), 20, 1e-2, interp, quad_out=quad)
        cpu_ok[i] = ok and z >= settings.reject_zncc
        cpu_p[i] = (u, ux, uy, v, vx, vy, *quad)
        cpu_z[i] = z
    np.testing.assert_array_equal(accepted, cpu_ok)
    for column, origin in ((0, points[:, 0]), (3, points[:, 1])):
        a = (origin[accepted] + cpu_p[accepted, column]).astype(np.float32).astype(float)
        b = (origin[accepted] + result.p[accepted, column]).astype(np.float32).astype(float)
        assert np.max(np.abs(a - b)) <= FLOAT32_STEP
        assert np.mean(a == b) > 0.98
    assert np.max(np.abs(cpu_p[accepted][:, [1, 2, 4, 5]] - result.p[accepted][:, [1, 2, 4, 5]])) < GRADIENT_TOL
    assert np.max(np.abs(cpu_p[accepted, 6:12] - result.p[accepted, 6:12])) < GRADIENT_TOL / half
    assert np.max(np.abs(cpu_z[accepted] - result.zncc[accepted])) < ZNCC_TOL
    # The second derivatives follow the imposed field.
    np.testing.assert_allclose(np.median(result.p[accepted, 6:12], axis=0), SECOND, atol=1e-4)


# ------------------------------------------------- fixed-reference frame

def _fixed_pair(subset, search, interp, seed_retry, seed=9):
    reference = _speckle(256, seed)
    current = _curved(reference, (2.6, -3.4), SECOND)
    params = DICParameters(
        method="TplMatch", subset_size=subset, step_size=8, search_range=search,
        subpixel_method="icgn", icgn_interp=interp, icgn_fallback="nan",
        icgn_seed_retry=seed_retry, n_workers=1, use_gpu=False, icgn_shape="quadratic",
        strain_source="icgn_affine" if seed_retry else "grid")
    engine = DICEngine(params)
    try:
        engine.set_reference_image(reference, (0, 0) + reference.shape[::-1])
        centers = engine._backend._poi0.copy()
        cpu = engine.process_frame(current)
        ref_image = np.array(engine._backend._ref, copy=True)
        cur_image = np.array(engine._backend.prepare_matching_frame(current), copy=True)
    finally:
        engine.close()
    geometry = ZNCCGeometry(subset, search)
    with OpenCVCPUZNCCMatcher(ref_image, centers, geometry, n_workers=1) as matcher:
        compact = matcher.match(cur_image)
    tx = np.rint(centers[:, 0]).astype(np.int64)
    ty = np.rint(centers[:, 1]).astype(np.int64)
    pre = ir.prepare_reference(ref_image, tx, ty, subset, shape="quadratic")
    prepared = ir.prepare_current(cur_image, interp)
    settings = ir.ICGNSettings(interpolation=interp, max_iter=params.icgn_max_iter,
                               conv_tol=params.icgn_conv_tol, reject_zncc=params.icgn_reject_zncc,
                               seed_retry=seed_retry, seed_retry_max_dev=params.icgn_seed_retry_max_dev,
                               shape="quadratic")
    result = ir.run_fixed_reference_icgn(compact, geometry, centers.astype(np.float64), pre,
                                         prepared, ref_image.shape, settings)
    rows = ir.rows_from_result(result, centers.astype(np.float64), tx, ty)
    return cpu, centers, result, rows


def _stored_delta(cpu, centers, result, rows):
    accepted = result.accepted
    cpu_uv = cpu.displacements.reshape(-1, 2)
    np.testing.assert_array_equal(accepted, np.all(np.isfinite(cpu_uv), axis=1))
    uv = np.full((len(centers), 2), np.nan, dtype=np.float32)
    uv[accepted, 0] = (rows[accepted, 3] - centers[accepted, 0].astype(np.float64)).astype(np.float32)
    uv[accepted, 1] = (rows[accepted, 4] - centers[accepted, 1].astype(np.float64)).astype(np.float32)
    return np.max(np.abs(cpu_uv[accepted].astype(float) - uv[accepted].astype(float)), axis=1)


@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
@pytest.mark.parametrize("subset,search,seed_retry", [(13, 40, True), (21, 12, False)])
def test_fixed_reference_frame_reproduces_the_cpu(interp, subset, search, seed_retry):
    cpu, centers, result, rows = _fixed_pair(subset, search, interp, seed_retry)
    accepted = result.accepted
    assert 0.8 * len(centers) < accepted.sum() < len(centers)  # rejections occur
    delta = _stored_delta(cpu, centers, result, rows)
    assert delta.max() <= FLOAT32_STEP
    assert np.mean(delta == 0.0) > 0.98
    assert np.max(np.abs(cpu.correlation.ravel()[accepted] - rows[accepted, 5])) < ZNCC_TOL
    assert result.p.shape == (len(centers), 12)
    if seed_retry:
        gradients = np.column_stack([cpu.affine_dudx.ravel(), cpu.affine_dudy.ravel(),
                                     cpu.affine_dvdx.ravel(), cpu.affine_dvdy.ravel()])
        assert np.max(np.abs(gradients[accepted] - rows[accepted, 6:10])) < GRADIENT_TOL
        # The neighbour-seeded retry ran. On this input every point it retries
        # lies on the clipped top or right edge, where the true position leaves
        # the image; up to 1.28.2 it "rescued" one or two of them from neighbours
        # whose folded warps had been accepted (49 and 59 px from the truth),
        # which the fold test now refuses (worker 0.14.5). A rescue from correct
        # quadratic predictions is checked in tests/test_icgn_fold_and_departure.py.
        assert result.retry_rounds >= 1
    # The rows keep twelve columns; the second derivatives stay in the worker.
    assert rows.shape == (len(centers), 12)


def test_quadratic_refinement_returns_float64_like_the_affine_one():
    # The engine stores the displacement as the float32 rounding of the float64
    # difference from the float32 grid; a Python float would subtract in float32.
    cpu, centers, result, rows = _fixed_pair(21, 12, "bspline5", False)
    delta = _stored_delta(cpu, centers, result, rows)
    assert delta.max() <= FLOAT32_STEP
    assert np.mean(delta == 0.0) > 0.98


# ------------------------------------------ carry-over route, emulated

SIZE = 160


def _curved_texture_image(texture, k):
    """The analytic texture under a translation plus a curved field growing with k."""
    frequency, phase, amplitude = texture
    yy, xx = np.indices((SIZE, SIZE), dtype=np.float64)
    c = (SIZE - 1) / 2.0
    a = 0.5 * k
    second = tuple(a * value for value in (4.0e-4, -2.0e-4, 3.0e-4, -3.0e-4, 2.0e-4, -4.0e-4))
    shift = (1.5 * k, -1.0 * k)
    x, y = xx.copy(), yy.copy()
    for _ in range(60):
        dx, dy = x - c, y - c
        u = shift[0] + .5 * second[0] * dx * dx + second[1] * dx * dy + .5 * second[2] * dy * dy
        v = shift[1] + .5 * second[3] * dx * dx + second[4] * dx * dy + .5 * second[5] * dy * dy
        x, y = xx - u, yy - v
    value = np.full(xx.shape, 100.0)
    for f, ph, amp in zip(frequency, phase, amplitude):
        value += 12 * amp * np.cos(2 * np.pi * (x * f[0] + y * f[1]) + ph)
    return value.astype(np.float32)


class _QuadraticRefiner:
    """The worker's NumPy IC-GN (quadratic) in place of the CUDA kernel; slot 2i is point i.

    As in tests/test_gpu_carryover.py the invariants use the CPU's LAPACK inverse.
    """

    def __init__(self, reference, centers, subset_size, settings):
        cx, cy = np.rint(centers[:, 0]).astype(np.int64), np.rint(centers[:, 1]).astype(np.int64)
        self.points = ir.prepare_reference(reference, cx, cy, subset_size, inverse="lapack",
                                           shape=settings.shape)
        self.precomp = self.points
        self.settings = settings
        self.last_kernel_ms = 0.0
        self.starts = []

    def prepare_frame(self, image):
        self.last_kernel_ms = 0.0
        return ir.prepare_current(image, self.settings.interpolation)

    def refine_batch(self, prepared, shape, settings, precomp, rows, ox, oy, initial, valid, *, backend):
        assert backend == "cuda" and precomp is self.precomp and settings.shape == self.settings.shape
        rows = np.asarray(rows)
        assert np.all(rows % 2 == 0)
        initial = np.asarray(initial, dtype=np.float64)
        assert initial.shape == (len(rows), ir.p_width(settings.shape))
        self.starts.append(initial.copy())
        self.last_kernel_ms += 0.1
        return ir.refine_batch(prepared, shape, settings, self.points, rows // 2, ox, oy, initial, valid)


def _quadratic_session(reference, centers, params, state, metadata):
    s = _EmulatedSession.__new__(_EmulatedSession)
    s.metadata = protocol.validate_metadata(metadata, "init")
    s.mode = s.metadata["mode"]
    s.n, s.ss = len(centers), int(params.subset_size)
    s.method = params.subpixel_method
    s.settings = (ir.ICGNSettings(
        interpolation=params.icgn_interp, max_iter=int(params.icgn_max_iter),
        conv_tol=float(params.icgn_conv_tol), reject_zncc=float(params.icgn_reject_zncc),
        seed_retry=False, seed_retry_max_dev=float(params.icgn_seed_retry_max_dev),
        shape=str(params.icgn_shape)) if s.method == "icgn" else None)
    s.state = protocol.freeze_arrays(protocol.validate_state_arrays(state, s.n, s.ss, s._warp_width()))
    s.geometry = ZNCCGeometry(s.ss, int(params.search_range))
    s.image_shape = tuple(reference.shape)
    s.device_index = 0
    s.carry_candidates = s.mode == "carryover" and s.method == "icgn" and params.icgn_interp == "bspline5"
    s.epoch = s.frame_index = s.processed_frames = 0
    s.phase, s.failed, s.closed = "ready", False, False
    s._lock = threading.RLock()
    s.slots = 2 * np.arange(s.n, dtype=np.int64)
    s.last_kernel_ms, s.last_algorithm, s.last_accepted = 0.0, "", 0
    s.last_status, s.last_retry_rounds, s.last_rescued = {}, 0, 0
    s._nonfinite_operations, s.capability = [], None
    s.matcher = _SeededMatcher(s.state["templates"], s.geometry, s.carry_candidates)
    s.refiner = (_QuadraticRefiner(reference, np.asarray(centers, dtype=np.float64), s.ss, s.settings)
                 if s.method == "icgn" else None)
    s.store = _Store(s.refiner.points.status if s.refiner is not None
                     else np.full(s.n, ir.STATUS_RUNNING, dtype=np.uint8))
    return s


class _QuadraticProvider(_EmulatedProvider):
    supports_icgn_quadratic = True

    def initialize(self, reference, centers, params, *, stateful_state=None):
        assert stateful_state is not None
        assert stateful_state["start_warps"].shape[1] == dic_engine.icgn_warp_width(params.icgn_shape)
        self.metadata = dict(schema_version=1, session_id="emulated", signature="0" * 64,
                             frame_index=0, state_epoch=0, mode="carryover",
                             global_motion_comp=bool(params.global_motion_comp),
                             icgn_fallback=str(params.icgn_fallback))
        self.session = _quadratic_session(np.asarray(reference, dtype=np.float32), centers, params,
                                          copy.deepcopy(stateful_state), self.metadata)
        self.states, self.frame_searches, self.candidate_counts, self.rows = [], [], [], []

    def match_stateful(self, current, *, state, frame_index, state_epoch):
        rows = super().match_stateful(current, state=state, frame_index=frame_index,
                                      state_epoch=state_epoch)
        self.rows.append(np.array(rows, copy=True))
        return rows


def _carry_params(**changes):
    values = dict(subset_size=21, step_size=12, search_range=6, fixed_reference_carryover=True,
                  subpixel_method="icgn", icgn_interp="bspline5", icgn_fallback="nan",
                  icgn_shape="quadratic", n_workers=1, extra={"intensity_mode": "native"})
    values.update(changes)
    return DICParameters(**values)


def _carry_pair(params, frames):
    texture = _texture()
    provider = _QuadraticProvider()
    engines = (DICEngine(copy.deepcopy(params)), DICEngine(copy.deepcopy(params), zncc_provider=provider))
    out = ([], [])
    try:
        for engine in engines:
            engine.set_reference_image(_curved_texture_image(texture, 0), (30, 30, 100, 100))
        for k in frames:
            image = _curved_texture_image(texture, k)
            for engine, store in zip(engines, out):
                result = engine.process_frame(image)
                backend = engine._backend
                store.append(dict(displacements=np.array(result.displacements, dtype=np.float64),
                                  age=backend._carry_age.copy(), warp=backend._carry_warp.copy(),
                                  counts=dict(backend.last_carryover_diagnostics)))
    finally:
        for engine in engines:
            engine.close()
    return out[0], out[1], provider


def _assert_carry_same(cpu, gpu, tol, half):
    assert len(cpu) == len(gpu)
    for a, b in zip(cpu, gpu):
        assert a["counts"] == b["counts"]
        np.testing.assert_array_equal(a["age"], b["age"])
        np.testing.assert_array_equal(np.isfinite(a["displacements"]), np.isfinite(b["displacements"]))
        np.testing.assert_allclose(a["displacements"], b["displacements"], atol=tol, rtol=0, equal_nan=True)
        assert a["warp"].shape == b["warp"].shape and a["warp"].shape[1] == 12
        np.testing.assert_allclose(a["warp"][:, :6], b["warp"][:, :6], atol=tol, rtol=0)
        np.testing.assert_allclose(a["warp"][:, 6:], b["warp"][:, 6:], atol=tol / half, rtol=0)


@pytest.mark.parametrize("changes", [dict(), dict(icgn_interp="bspline3"), dict(icgn_fallback="parabola")])
def test_carry_over_route_reproduces_the_cpu_with_the_quadratic_shape(changes):
    params = _carry_params(**changes)
    cpu, gpu, provider = _carry_pair(params, range(1, 6))
    _assert_carry_same(cpu, gpu, 1e-6, params.subset_size // 2)
    n = gpu[0]["counts"]["points"]
    # The first image searches every point; later images start from the
    # carried twelve-value warps (the translation exceeds the 6 px search).
    assert gpu[0]["counts"]["from_search"] == n
    assert all(frame["counts"]["from_start"] == n for frame in gpu[1:])
    rows = provider.rows[-1]
    assert rows.shape == (n, protocol.QUADRATIC_ROW_WIDTH)
    found = rows[:, 1] == 1
    assert np.isfinite(rows[found, 14:20]).all() and np.isnan(rows[~found, 14:20]).all()
    # The carried second derivatives follow the field of the last image (k = 5).
    expected = tuple(2.5 * value for value in (4.0e-4, -2.0e-4, 3.0e-4, -3.0e-4, 2.0e-4, -4.0e-4))
    np.testing.assert_allclose(np.median(gpu[-1]["warp"][:, 6:], axis=0), expected, atol=5e-5)
    # Every start after the first image carried its second derivatives.
    starts = provider.session.refiner.starts
    assert all(start.shape[1] == 12 for start in starts)
    assert np.any(np.abs(starts[-1][:, 6:]) > 1e-4)


def test_carry_over_starts_searches_and_fallbacks_use_the_cpu_initial_values():
    """Start refinement, searched peak and parabola fallback, value by value."""
    texture = _texture()
    params = _carry_params(icgn_fallback="parabola")
    engine = DICEngine(copy.deepcopy(params))
    try:
        engine.set_reference_image(_curved_texture_image(texture, 0), (30, 30, 100, 100))
        engine._backend._gpu_template_epochs = np.zeros(len(engine._backend._poi0), dtype=np.int64)
        state = engine._backend._gpu_state_snapshot()
        poi0 = engine._backend._poi0.astype(np.float64)
    finally:
        engine.close()
    n = len(poi0)
    rng = np.random.default_rng(3)
    starts = np.zeros((n, 12))
    starts[:, 0] = 1.5 + rng.normal(0, 0.3, n)
    starts[:, 1] = -1.0 + rng.normal(0, 0.3, n)
    starts[:, 2:6] = rng.normal(0, 2e-3, (n, 4))
    starts[:, 6:12] = rng.normal(0, 3e-4, (n, 6))
    state["start_warps"] = starts
    has = np.ones(n, dtype=np.uint8)
    has[::3] = 0
    state["has_start"] = has
    state["research_below"] = np.full(n, 1.5)  # every carried start is searched as well
    metadata = dict(schema_version=1, session_id="emulated", signature="0" * 64, frame_index=0,
                    state_epoch=0, mode="carryover", global_motion_comp=False, icgn_fallback="parabola")
    session = _quadratic_session(_curved_texture_image(texture, 0), poi0, params, state, metadata)
    header = dict(schema_version=1, session_id="emulated", signature="0" * 64, frame_index=0, state_epoch=0)
    rows, _ = session.match(_curved_texture_image(texture, 1), header, state)
    first, searched = session.refiner.starts[:2]
    with_start = np.flatnonzero(has == 1)
    ru, rv = np.rint(starts[with_start, 0]), np.rint(starts[with_start, 1])
    expected_first = np.column_stack((starts[with_start, 0] - ru, starts[with_start, 2],
                                      starts[with_start, 3], starts[with_start, 1] - rv,
                                      starts[with_start, 4], starts[with_start, 5],
                                      starts[with_start, 6:12]))
    np.testing.assert_array_equal(first, expected_first)
    expected_search = np.zeros((n, 12))
    expected_search[:, [1, 2, 4, 5]] = np.where(has[:, None] == 1, starts[:, 2:6], 0.0)
    expected_search[:, 6:12] = np.where(has[:, None] == 1, starts[:, 6:12], 0.0)
    np.testing.assert_array_equal(searched, expected_search)
    assert rows.shape == (n, 20)
    assert np.isfinite(rows[rows[:, 1] == 1, 14:20]).all()


def test_carry_over_parabola_fallback_keeps_the_start_second_derivatives():
    texture = _texture()
    params = _carry_params(icgn_fallback="parabola", icgn_reject_zncc=1.0)
    engine = DICEngine(copy.deepcopy(params))
    try:
        engine.set_reference_image(_curved_texture_image(texture, 0), (30, 30, 100, 100))
        engine._backend._gpu_template_epochs = np.zeros(len(engine._backend._poi0), dtype=np.int64)
        state = engine._backend._gpu_state_snapshot()
        poi0 = engine._backend._poi0.astype(np.float64)
    finally:
        engine.close()
    n = len(poi0)
    starts = np.zeros((n, 12))
    starts[:, 0], starts[:, 1] = 1.4, -0.9
    starts[:, 2:6] = 1e-3
    starts[:, 6:12] = (1e-4, -2e-4, 3e-4, -4e-4, 5e-4, -6e-4)
    has = np.ones(n, dtype=np.uint8)
    has[0] = 0
    state["start_warps"], state["has_start"] = starts, has
    state["research_below"] = np.full(n, np.nan)
    metadata = dict(schema_version=1, session_id="emulated", signature="0" * 64, frame_index=0,
                    state_epoch=0, mode="carryover", global_motion_comp=False, icgn_fallback="parabola")
    session = _quadratic_session(_curved_texture_image(texture, 0), poi0, params, state, metadata)
    header = dict(schema_version=1, session_id="emulated", signature="0" * 64, frame_index=0, state_epoch=0)
    rows, _ = session.match(_curved_texture_image(texture, 1), header, state)
    fitted = rows[:, 5] == protocol.CARRY_FALLBACK_FIT
    assert fitted.sum() == n  # rejection 1.0: every point is fitted
    np.testing.assert_array_equal(rows[1:, 14:20], np.tile(starts[0, 6:12], (n - 1, 1)))
    np.testing.assert_array_equal(rows[0, 14:20], np.zeros(6))
    np.testing.assert_array_equal(rows[1:, 8:12], np.full((n - 1, 4), 1e-3))


# ------------------------------------- fixed, sequential and adaptive rows

class _FixedRefiner:
    """Returns one fixed twelve-value warp for every refined subset."""

    def __init__(self, p, zncc=0.97):
        self.p = np.asarray(p, dtype=np.float64)
        self.zncc = zncc
        self.precomp = SimpleNamespace(shape="quadratic")
        self.last_kernel_ms = 0.0
        self.starts = []

    def prepare_frame(self, image):
        return "frame"

    def refine_batch(self, prepared, shape, settings, precomp, rows, ox, oy, initial, valid, *, backend):
        m = len(rows)
        self.starts.append(np.array(initial, copy=True))
        self.origins = np.column_stack((ox, oy))
        return ir.RefineResult(p=np.tile(self.p, (m, 1)), zncc=np.full(m, self.zncc),
                               iterations=np.full(m, 3, dtype=np.int32),
                               status=np.zeros(m, dtype=np.uint8), converged=np.ones(m, dtype=bool))


def _row_session(mode, p, n=2):
    s = StatefulZNCCSession.__new__(StatefulZNCCSession)
    s.n, s.ss, s.image_shape, s.device_index = n, 5, (32, 32), 0
    s.geometry, s.method = ZNCCGeometry(5, 4), "icgn"
    s.metadata = dict(schema_version=1, session_id="test", signature="a" * 64, frame_index=0,
                      state_epoch=0, mode=mode, global_motion_comp=False, icgn_fallback="nan")
    s.mode = mode
    s.settings = ir.ICGNSettings(seed_retry=False, shape="quadratic", reject_zncc=0.5)
    data = {k: np.zeros(shape, dtype=dtype)
            for k, (dtype, shape) in protocol.array_specs(n, 5, 12).items()}
    data["point_ids"][:] = np.arange(n)
    data["templates"][:] = np.arange(25, dtype=np.float32).reshape(5, 5)
    data["reference_centers"][:] = (12.25, 13.375)
    data["search_centers"][:] = (12.25, 13.375)
    data["offsets"][:] = (.25, .375)
    data["active"][:] = data["template_valid"][:] = 1
    s.state = protocol.freeze_arrays(data)
    s.slots = np.arange(n, dtype=np.int64) * 2
    s.refiner = _FixedRefiner(p)
    s.matcher = SimpleNamespace(score_seeded_positions=lambda *a, **k: np.full(n, 0.9),
                                last_nonfinite_preprocessing={})
    s._nonfinite_operations = []
    return s, data


def _compact(n=2, x=4, y=4):
    return CompactZNCCResult(np.full(n, x), np.full(n, y), np.full(n, .85, dtype=np.float32),
                             np.tile(np.array([.85, .5, .6, .45, .65], dtype=np.float32), (n, 1)),
                             np.ones(n, dtype=bool), "cuda:0", n, 0,
                             response_bounds=np.tile(np.array([0, 9, 0, 9], dtype=np.int32), (n, 1)))


P12 = np.array([0.31, 0.012, -0.004, -0.27, 0.003, 0.009,
                1.3e-3, -0.7e-3, 0.9e-3, -0.8e-3, 1.1e-3, -0.5e-3])


@pytest.mark.parametrize("mode", ["fixed", "sequential", "adaptive"])
def test_stateful_rows_bend_the_material_offset_as_the_cpu(mode):
    s, data = _row_session(mode, P12)
    rounded = np.rint(data["search_centers"]).astype(np.int64)
    rows = s._rows(np.zeros((32, 32), np.float32), data, rounded, np.zeros((2, 2), np.int64),
                   np.ones(2, bool), _compact())
    assert rows.shape == (2, protocol.QUADRATIC_ROW_WIDTH)
    assert all(start.shape[1] == 12 and not start.any() for start in s.refiner.starts)
    u, ux, uy, v, vx, vy, uxx, uxy, uyy, vxx, vxy, vyy = (float(value) for value in P12)
    ox, oy = 0.25, 0.375
    if mode == "adaptive":
        # Highest-ZNCC origin of the adaptive candidates (equal ZNCC: the first).
        cx = float(s.refiner.origins[0, 0]) + u
        cy = float(s.refiner.origins[0, 1]) + v
        x = cx + (1.0 + ux) * ox + uy * oy
        y = cy + vx * ox + (1.0 + vy) * oy
    else:
        peak = rounded[0] - 4 + np.array([4, 4])
        cx, cy = float(peak[0]) + u, float(peak[1]) + v
        tpx, tpy = 12.25, 13.375
        x = tpx + (cx - round(tpx))
        y = tpy + (cy - round(tpy))
        x += ux * ox + uy * oy
        y += vx * ox + vy * oy
    x += 0.5 * uxx * ox * ox + uxy * ox * oy + 0.5 * uyy * oy * oy
    y += 0.5 * vxx * ox * ox + vxy * ox * oy + 0.5 * vyy * oy * oy
    assert rows[0, 2] == x and rows[0, 3] == y
    np.testing.assert_array_equal(rows[:, 14:20], np.tile(P12[6:12], (2, 1)))
    np.testing.assert_array_equal(rows[:, 8:12], np.tile(P12[[1, 2, 4, 5]], (2, 1)))


def test_stateful_peak_fit_rows_have_zero_second_derivatives():
    s, data = _row_session("fixed", P12)
    s.metadata = dict(s.metadata, icgn_fallback="parabola")
    s.refiner.zncc = 0.1   # IC-GN rejected: the parabola fit fills the rows
    s._peak_offsets = lambda image, state, rounded, compact, ids, method, corrected: {
        int(i): (0.1, -0.2) for i in ids}
    rounded = np.rint(data["search_centers"]).astype(np.int64)
    rows = s._rows(np.zeros((32, 32), np.float32), data, rounded, np.zeros((2, 2), np.int64),
                   np.ones(2, bool), _compact())
    assert np.all(rows[:, 1] == 1) and np.isfinite(rows[:, 2:4]).all()
    np.testing.assert_array_equal(rows[:, 14:20], np.zeros((2, 6)))
    np.testing.assert_array_equal(rows[:, 8:12], np.zeros((2, 4)))


def test_stateful_rejected_rows_have_nan_second_derivatives():
    s, data = _row_session("fixed", P12)
    s.refiner.zncc = 0.1   # rejected, icgn_fallback="nan"
    rounded = np.rint(data["search_centers"]).astype(np.int64)
    rows = s._rows(np.zeros((32, 32), np.float32), data, rounded, np.zeros((2, 2), np.int64),
                   np.ones(2, bool), _compact())
    assert np.all(np.isnan(rows[:, 14:20])) and np.all(np.isnan(rows[:, 2:4]))


# ------------------------------------------------------------------- wire

def test_protocol_widths_follow_the_shape():
    assert protocol.warp_width_for("icgn", "quadratic") == 12
    assert protocol.warp_width_for("icgn", "affine") == 6
    assert protocol.warp_width_for("parabola", "quadratic") == 6
    assert protocol.row_width_for(12) == protocol.QUADRATIC_ROW_WIDTH == 20
    assert protocol.row_width_for(6) == protocol.ROW_WIDTH == 14
    assert protocol.QUADRATIC_ROW_COLUMNS[:14] == protocol.ROW_COLUMNS
    with pytest.raises(ValueError):
        protocol.row_width_for(8)
    n, ss = 3, 5
    arrays = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in protocol.array_specs(n, ss, 12).items()}
    arrays["point_ids"][:] = np.arange(n)
    assert arrays["start_warps"].shape == (n, 12)
    protocol.validate_state_arrays(arrays, n, ss, 12)
    with pytest.raises(ValueError, match="start_warps"):
        protocol.validate_state_arrays(arrays, n, ss)
    assert protocol.carry_frame_specs(n, 12)["start_warps"][1] == (n, 12)
    per = protocol.carry_frame_arrays(arrays, n, warp_width=12)
    assert per["start_warps"].shape == (n, 12)
    with pytest.raises(ValueError):
        protocol.carry_frame_arrays(arrays, n)


def _icgn_request(**changes):
    icgn = {"interpolation": "bspline5", "max_iter": 20, "conv_tol": 0.01, "reject_zncc": 0.5,
            "seed_retry": False, "seed_retry_max_dev": 2.0, "candidate_switch": False,
            "candidate_trigger_delta": 0.02, "candidate_min_zncc": 0.99, "candidate_min_gain": 0.005,
            "candidate_limit": 3, "candidate_exclusion_radius": 3, "grid_rows": 2, "grid_cols": 2,
            "shape": "quadratic"}
    icgn.update(changes)
    return icgn


def test_worker_and_client_carry_the_shape_key():
    assert worker_module._ICGN_REQUEST_KEYS == client_module._ICGN_CONFIG_KEYS
    assert "shape" in worker_module._ICGN_REQUEST_KEYS
    method, settings, grid = worker_module._parse_subpixel_request(
        {"subpixel_method": "icgn", "icgn": _icgn_request()}, 4)
    assert settings.shape == "quadratic" and grid == (2, 2)
    for bad in ("cubic", 2, None):
        with pytest.raises(worker_module._ProtocolViolation, match="shape"):
            worker_module._parse_subpixel_request(
                {"subpixel_method": "icgn", "icgn": _icgn_request(shape=bad)}, 4)
    missing = _icgn_request()
    del missing["shape"]
    with pytest.raises(worker_module._ProtocolViolation, match="shape"):
        worker_module._parse_subpixel_request({"subpixel_method": "icgn", "icgn": missing}, 4)
    assert client_module._normalize_icgn_config(_icgn_request(), 4)["shape"] == "quadratic"
    with pytest.raises(ValueError, match="shape"):
        client_module._normalize_icgn_config(_icgn_request(shape="cubic"), 4)


def _qparams(**changes):
    values = dict(subset_size=21, step_size=10, search_range=8, subpixel_method="icgn",
                  icgn_interp="bspline5", icgn_shape="quadratic", n_workers=1)
    values.update(changes)
    return DICParameters(**values)


def test_provider_sends_signs_and_checks_the_shape():
    centers = np.array([[60., 60.], [70., 60.], [60., 70.], [70., 70.]])
    assert provider_module.Shinari2DZNCCProvider.supports_icgn_quadratic is True
    assert provider_module._icgn_worker_settings(_qparams(), centers)["shape"] == "quadratic"
    assert provider_module._icgn_worker_settings(_qparams(icgn_shape="affine"), centers)["shape"] == "affine"
    assert (provider_module._parameter_signature(_qparams())
            != provider_module._parameter_signature(_qparams(icgn_shape="affine")))
    record = {"icgn": {"interpolation": "bspline5", "shape": "quadratic", "actual_device": "cuda:0"}}
    failures = provider_module.Shinari2DZNCCProvider._icgn_record_failures
    assert failures(record, "bspline5", "quadratic") == []
    assert failures(record, "bspline5", "affine")
    legacy = {"icgn": {"interpolation": "bspline5", "actual_device": "cuda:0"}}
    assert failures(legacy, "bspline5") == [] and failures(legacy, "bspline5", "quadratic")


def _stateful_provider(params, rows, n):
    p = object.__new__(provider_module.Shinari2DZNCCProvider)
    metadata = {"schema_version": 1, "session_id": "s", "signature": "a" * 64, "mode": "carryover"}
    record = {"selected_backend": "cuda-fused", "selected_engine": "fused", "fused_qualified": True,
              "numerical_mode": "fast", "input_dtype": "float32", "image_edge_policy": "one_sided",
              "last_actual_device": "cuda:0", "last_algorithm": "cupy-fused-shared",
              "last_cpu_verified_subsets": 0, "session_failed": False, "last_subpixel_method": "icgn",
              "icgn": {"interpolation": "bspline5", "shape": str(params.icgn_shape), "actual_device": "cuda:0"},
              "stateful": {**metadata, "frame_index": 0, "state_epoch": 0}}
    client = SimpleNamespace(match_stateful=lambda *a, **k: (rows, copy.deepcopy(record)))
    p._require_ready = lambda: (client, params)
    p._reference_shape, p._reference_dtype = (8, 8), np.dtype(np.float32)
    p._subset_count, p._stateful_metadata = n, metadata
    p._last_execution_record = {}
    return p


def test_provider_accepts_only_coherent_quadratic_stateful_rows():
    n = 3
    params = _qparams(fixed_reference_carryover=True)
    rows = np.full((n, 20), np.nan)
    rows[:, 0] = np.arange(n)
    rows[:, 1] = [1, 1, 0]
    rows[:2, 2:12] = 1.0
    rows[:2, 5] = protocol.CARRY_FROM_START
    rows[2, 5] = protocol.CARRY_FAILED
    rows[:, 12], rows[:, 13] = 0, 3
    rows[:2, 14:20] = 1e-4
    state = {"active": np.ones(n, np.uint8)}
    call = lambda matrix: _stateful_provider(params, matrix, n).match_stateful(
        np.zeros((8, 8), np.float32), state=state, frame_index=0, state_epoch=0)
    assert call(rows.copy()).shape == (n, 20)
    for damage in ("width", "nan_in_found", "value_in_failed", "inf", "partial"):
        bad = rows.copy()
        if damage == "width":
            bad = bad[:, :14]
        elif damage == "nan_in_found":
            bad[0, 16] = np.nan
        elif damage == "value_in_failed":
            bad[2, 14:20] = 0.0
        elif damage == "inf":
            bad[1, 15] = np.inf
        else:
            bad[2, 14] = 0.0
        with pytest.raises(provider_module.Shinari2DIntegrationError):
            call(bad)
    # An affine session keeps fourteen columns.
    affine = _stateful_provider(_qparams(fixed_reference_carryover=True, icgn_shape="affine"),
                                rows[:, :14].copy(), n)
    record = affine._require_ready()[0].match_stateful()[1]
    assert record["icgn"]["shape"] == "affine"
    assert affine.match_stateful(np.zeros((8, 8), np.float32), state=state, frame_index=0,
                                 state_epoch=0).shape == (n, 14)


# --------------------------------------------------------- capabilities

def test_capability_keys_name_the_quadratic_shape():
    assert len(ge.GPU_CAPABILITY_KEYS) == 56 and len(set(ge.GPU_CAPABILITY_KEYS)) == 56
    quadratic = [key for key in ge.GPU_CAPABILITY_KEYS if "quadratic:" in key]
    assert len(quadratic) == 20
    affine_icgn = [key for key in ge.GPU_CAPABILITY_KEYS if "icgn:" in key and "quadratic:" not in key]
    assert sorted(key.replace("quadratic:", "") for key in quadratic) == sorted(affine_icgn)
    assert all(key.index("quadratic:") + len("quadratic:") == key.index("icgn:") for key in quadratic)
    assert ge.gpu_capability_key(_qparams()) == "quadratic:icgn:bspline5"
    assert ge.gpu_capability_key(_qparams(fixed_reference_carryover=True, global_motion_comp=True)) \
        == "carryover:gmc:quadratic:icgn:bspline5"
    assert ge.gpu_capability_key(_qparams(update_reference=True, icgn_interp="bspline3")) \
        == "sequential:quadratic:icgn:bspline3"
    progressive = _qparams(extra={"progressive_subset": {"enabled": True, "start_subset_size": 33,
                                                         "subset_step": 4, "refine_search_radii": [4, 8]}})
    assert ge.gpu_capability_key(progressive) == "progressive:quadratic:icgn:bspline5"
    assert ge.gpu_capability_key(_qparams(icgn_shape="affine")) == "icgn:bspline5"
    assert "二次形状関数" in ge.gpu_capability_label("adaptive:gmc:quadratic:icgn:bspline3")
    cases = [name for name, key in ge._QUALIFICATION_CASE_CAPABILITY.items() if "quadratic:" in key]
    assert sorted(cases) == sorted([*(f"X{i}" for i in range(29, 45)), "P05", "P06", "P09", "P10",
                                    "Q05", "Q06"])
    for key in quadratic:
        assert ge._QUALIFICATION_SOAK_CASE[key] == "L-icgn-quadratic"
    assert not ge._unsupported_setting_reasons(_qparams(), np.zeros((64, 64), np.float32), 10)


def test_quadratic_capabilities_depend_on_their_affine_and_fixed_quadratic_keys():
    cases = {name: {"sha256": "0" * 64, "passed": True}
             for name in (*ge._QUALIFICATION_MATRIX_CASES, *ge._QUALIFICATION_EXTRA_CASES)}
    assert all(ge._qualification_expected_capabilities(cases).values())

    def failed(case):
        damaged = copy.deepcopy(cases)
        damaged[case]["passed"] = False
        return {key for key, value in ge._qualification_expected_capabilities(damaged).items() if not value}

    # The fixed-reference quadratic bspline5 case withdraws every quadratic bspline5 key.
    assert failed("X30") == {key for key in ge._GPU_QUADRATIC_KEYS if key.endswith("bspline5")}
    # An affine route's case also withdraws its quadratic pair.
    assert failed("X28") == {"carryover:gmc:icgn:bspline5", "carryover:gmc:quadratic:icgn:bspline5"}
    # A quadratic route's case withdraws only that key and, for progressive
    # analysis and the incremental initial guess, their combination's key.
    assert failed("X44") == {"carryover:gmc:quadratic:icgn:bspline5"}
    assert failed("X42") == {"carryover:quadratic:icgn:bspline5",
                             "progressive:carryover:quadratic:icgn:bspline5"}
    assert failed("P06") == {"progressive:quadratic:icgn:bspline5",
                             "progressive:carryover:quadratic:icgn:bspline5"}
    assert failed("P10") == {"progressive:quadratic:icgn:bspline5",
                             "progressive:carryover:quadratic:icgn:bspline5"}
    # The combination's own quadratic case withdraws only its key; its affine
    # case withdraws the quadratic pair as well.
    assert failed("Q06") == {"progressive:carryover:quadratic:icgn:bspline5"}
    assert failed("Q05") == {"progressive:carryover:quadratic:icgn:bspline3"}
    assert failed("Q04") == {"progressive:carryover:icgn:bspline5",
                             "progressive:carryover:quadratic:icgn:bspline5"}
    assert failed("L-icgn-quadratic") == set(ge._GPU_QUADRATIC_KEYS)
    # The quadratic soak does not gate the affine keys.
    assert not failed("L-icgn-quadratic") & set(ge._GPU_STATEFUL_KEYS)


def test_engine_accepts_the_declaring_provider_and_refuses_others():
    class Declaring:
        supports_icgn = True
        supports_stateful = True
        supports_icgn_quadratic = provider_module.Shinari2DZNCCProvider.supports_icgn_quadratic

        def close(self):
            pass

    OpenCVBackend(_qparams(), zncc_provider=Declaring())
    Declaring.supports_icgn_quadratic = False
    with pytest.raises(ValueError, match="icgn_shape"):
        OpenCVBackend(_qparams(), zncc_provider=Declaring())


def test_cuda_store_test_template_helper_matches_the_engine():
    """tests/test_gpu_icgn_cuda.py runs in the GPU environment without the engine."""
    from tests.test_gpu_icgn_cuda import _template_block
    reference = _speckle(128, 23).astype(np.float32)
    xs = np.arange(20, 110, 15)
    centers = np.asarray([(x, y) for y in xs for x in xs], dtype=np.float64)
    templates, rings, edges, valid = OpenCVBackend._reference_template_block(reference, centers, 15)
    assert valid.all()
    for expected, actual in zip((templates, rings, edges), _template_block(reference, centers, 15)):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
