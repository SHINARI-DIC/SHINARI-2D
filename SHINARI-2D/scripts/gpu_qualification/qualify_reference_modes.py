"""Exercise real product GPU sequences, including CPU-owned reference state.

Run with the product Python and the guarded qualification session. Every GPU
case uses GPU-required mode. Inputs, limits and modes are fixed in this module
and extension_contract; timing is diagnostic and never decides acceptance.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from src.core import gpu_execution as ge
from src.core.dic_engine import DICEngine, DICParameters
from scripts.gpu_selfcheck import _matrix_identity, _matrix_directory, _matrix_write_report
from scripts.gpu_qualification.extension_contract import case_spec, metrics_pass, REQUIRED_FLAGS, EXTENSION_LIMITS, expected_frame_validity

STATE_FLOAT = ('_poi', '_a_pos', '_a_template_offset', '_gm_material_coordinates')
# Carried solutions: (u, v) within the displacement limit, gradients within
# the affine limit, the six second derivatives of a quadratic warp within the
# second_order limit (times the subset half width, extension_contract) and
# ZNCC within the correlation limit.
STATE_CARRY = ('_carry_warp', '_carry_score')
# Second derivatives (d2u/dx2, d2u/dxdy, d2u/dy2, d2v/dx2, d2v/dxdy, d2v/dy2;
# 1/px) of the reference-modes-quadratic-v1 field per frame index k (frame k
# has k times these values) about the image centre. At k = 6 the curvature
# alone moves the edge of a 21 px subset by up to about 0.1 px and the grid
# points of the case's region by up to about 2.1 px; with the affine part of
# _inputs at most about 3.7 px, within the 8 px search.
QUADRATIC_SECOND = (1.2e-4, -0.6e-4, 0.9e-4, -0.8e-4, 1.1e-4, -0.5e-4)
STATE_DECISIONS = ('_a_fail', '_a_lost', '_sequential_lost', '_carry_age')
RESULT_FIELDS = {'displacements': 'displacement_px', 'correlation': 'correlation',
                 'grid_x': 'state_position_px', 'grid_y': 'state_position_px',
                 'exx': 'strain', 'eyy': 'strain', 'exy': 'strain',
                 'inplane_jacobian': 'jacobian', 'affine_dudx': 'affine',
                 'affine_dudy': 'affine', 'affine_dvdx': 'affine', 'affine_dvdy': 'affine'}


def _digest(array):
    a = np.asarray(array)
    return hashlib.sha256(str(a.shape).encode() + a.dtype.str.encode() + a.tobytes()).hexdigest()


def _snapshot(engine):
    backend = engine._backend
    state = {name: None if getattr(backend, name, None) is None else
             np.array(getattr(backend, name), copy=True)
             for name in (*STATE_FLOAT, *STATE_CARRY, *STATE_DECISIONS)}
    templates = getattr(backend, '_a_tmpl', None)
    state['templates'] = None if templates is None else [_digest(t) for t in templates]
    state['gmc'] = dict(getattr(backend, 'last_global_motion_diagnostics', None) or {})
    return state


def _inputs(size, frames, dtype, *, seed=20261023):
    rng = np.random.default_rng(seed)
    ref = cv2.GaussianBlur(rng.normal(127, 40, (size, size)).astype(np.float32), (0, 0), .8)
    values = []
    for index in range(frames):
        # A known weak affine field; generate each frame from the same image.
        k = index + 1
        matrix = np.array([[1 + .0003*k, .0002*k, .2*k],
                           [-.0001*k, 1 - .0002*k, -.15*k]], np.float64)
        values.append(cv2.warpAffine(ref, matrix, (size, size), flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REFLECT_101))
    def cast(a):
        if dtype == 'uint8':
            return np.clip(np.rint(a), 0, 255).astype(np.uint8)
        if dtype == 'uint16':
            return np.clip(np.rint(a*200), 0, 65535).astype(np.uint16)
        return np.asarray(a + 4096, dtype=dtype)
    return cast(ref), [cast(a) for a in values]


def _quadratic_inputs(size, frames, dtype, *, seed=20261023):
    """Frames of reference-modes-quadratic-v1: the affine field of ``_inputs`` plus k * QUADRATIC_SECOND.

    The displacement of frame k about the image centre (dx, dy) is the weak
    affine field of ``_inputs`` plus uxx dx^2/2 + uxy dx dy + uyy dy^2/2
    (likewise v) with k times QUADRATIC_SECOND; the inverse map is found by
    fixed-point iteration and the reference is resampled with cubic
    interpolation and reflected borders, as ``_inputs`` does.
    """
    rng = np.random.default_rng(seed)
    ref = cv2.GaussianBlur(rng.normal(127, 40, (size, size)).astype(np.float32), (0, 0), .8)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    c = (size - 1) / 2.0
    values = []
    for index in range(frames):
        k = index + 1
        uxx, uxy, uyy, vxx, vxy, vyy = (k * value for value in QUADRATIC_SECOND)
        x, y = xx.copy(), yy.copy()
        for _ in range(40):
            # The affine part of _inputs: x' = (1 + .0003k) x + .0002k y + .2k, ...
            u = .0003*k*x + .0002*k*y + .2*k
            v = -.0001*k*x - .0002*k*y - .15*k
            dx, dy = x - c, y - c
            u = u + .5*uxx*dx*dx + uxy*dx*dy + .5*uyy*dy*dy
            v = v + .5*vxx*dx*dx + vxy*dx*dy + .5*vyy*dy*dy
            x, y = xx - u, yy - v
        values.append(cv2.remap(ref, x.astype(np.float32), y.astype(np.float32), cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REFLECT_101))
    def cast(a):
        if dtype == 'uint8':
            return np.clip(np.rint(a), 0, 255).astype(np.uint8)
        if dtype == 'uint16':
            return np.clip(np.rint(a*200), 0, 65535).astype(np.uint16)
        return np.asarray(a + 4096, dtype=dtype)
    return cast(ref), [cast(a) for a in values]


def _params(capability, **kwargs):
    method = 'icgn' if 'icgn:' in capability else capability.split(':')[-1]
    return DICParameters(subset_size=21, search_range=8, step_size=24,
        subpixel_method=method, icgn_interp='bspline3' if capability.endswith('bspline3') else 'bspline5',
        icgn_shape='quadratic' if 'quadratic:' in capability else 'affine',
        adaptive_reference=capability.startswith('adaptive:'),
        update_reference=capability.startswith('sequential:'), global_motion_comp='gmc:' in capability,
        fixed_reference_carryover=capability.startswith('carryover:'),
        adaptive_update_threshold=.999, adaptive_min_correlation=.4, adaptive_max_fail=3,
        n_workers=1, extra={'intensity_mode': 'native'}, **kwargs)


def variants(case_id):
    spec = case_spec(case_id)
    if case_id.startswith('X'):
        make = _quadratic_inputs if spec['fixture'] == 'reference-modes-quadratic-v1' else _inputs
        ref, frames = make(spec['size'], spec['frames'], spec['dtype'])
        yield spec['capability'], _params(spec['capability']), ref, frames, (24, 24, 112, 112)
    elif case_id == 'E-dtype':
        for name in spec['variants']:
            dtype = name.split('-')[0] if not name.startswith('nonfinite') else 'float32'
            ref, frames = _inputs(160, 3, dtype)
            p = _params('icgn:bspline3' if not name.startswith('nonfinite') else 'parabola')
            if name.endswith('eightbit'):
                p.extra.pop('intensity_mode')
            if name.endswith('preprocess'):
                p.preprocess_blur_sigma = .4
            if name == 'nonfinite-outside-roi':
                for a in [ref, *frames]:
                    a[0, 0] = np.nan
                    a[0, 1] = np.inf
            if name == 'nonfinite-inside-search':
                # Only part of the grid sees the missing pixel. Preserve the
                # raw image so the CPU and GPU see identical OpenCV geometry.
                for a, missing in zip(frames, (np.nan, np.inf, -np.inf)):
                    a[74, 74] = missing
            yield name, p, ref, frames, (40, 40, 80, 80)
    elif case_id in ('E-capacity', 'E-capacity-quadratic'):
        for name in spec['variants']:
            ref, frames = _inputs(224, 2, 'uint8')
            method = name.rsplit('-', 2)[0]
            if name.startswith('parabola'):
                capability = 'parabola'
            elif method.startswith('icgn-quadratic-'):
                # The quadratic kernel in device-global sample storage.
                capability = 'quadratic:icgn:' + method.split('-')[-1]
            else:
                capability = method.replace('icgn-', 'icgn:')
            p = _params(capability)
            p.subset_size, p.search_range = (int(x) for x in name.rsplit('-', 2)[1:])
            p.step_size = 1000
            yield name, p, ref, frames, (0, 0, 224, 224)
    else:
        for name in spec['variants']:
            method = 'icgn:' + name.split('-')[-1]
            mode = name.split('-')[0]
            capability = ('' if mode == 'fixed' and 'gmc' not in name else mode + ':')
            capability += ('gmc:' if 'gmc' in name else '')
            capability += ('quadratic:' if 'quadratic' in name else '') + method
            ref, frames = _inputs(160, 3, 'uint8')
            p = _params(capability, icgn_fallback='parabola', icgn_reject_zncc=1.0)
            yield name, p, ref, frames, (24, 24, 112, 112)


def _run(params, reference, frames, roi, mode):
    states, frame_records = [], []
    p = replace(params, extra={**params.extra, 'gpu_execution': {'mode': mode}})
    def instrument(engine):
        original = engine.process_frame
        def process(*args, **kwargs):
            result = original(*args, **kwargs)
            states.append(_snapshot(engine))
            if mode == 'required':
                frame_records.append(dict(engine.execution_record))
            return result
        engine.process_frame = process
        return engine
    started = time.perf_counter()
    outcome = ge.execute_frame_sequence(p, reference, roi, lambda: iter(frames), len(frames),
        engine_factory=lambda *a, **k: instrument(DICEngine(*a, **k)),
        gpu_engine_factory=lambda *a, **k: instrument(ge.create_gpu_engine(*a, **k)))
    return outcome, states, frame_records, time.perf_counter() - started


def _compare_array(a, b, metrics, key):
    if a is None or b is None:
        metrics['shapes_equal'] &= a is None and b is None
        return
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        metrics['shapes_equal'] = False
        return
    ma, mb = np.isfinite(a), np.isfinite(b)
    metrics['finite_masks_equal'] &= bool(np.array_equal(ma, mb))
    paired = ma & mb
    if np.any(paired):
        metrics[key] = max(metrics[key], float(np.max(np.abs(a[paired].astype(float)-b[paired].astype(float)))))


def compare(cpu, gpu, cpu_states, gpu_states, frame_records, frames, half=10):
    """CPU/GPU agreement of one variant; ``half`` is the subset half width (px)."""
    metrics = {key: True for key in REQUIRED_FLAGS}
    metrics.update(dict.fromkeys(EXTENSION_LIMITS['icgn'], 0.0))
    metrics.update(gpu_frames=len(frame_records), gpu_points=0)
    metrics['complete_frames'] = len(cpu.results) == len(gpu.results) == len(cpu_states) == len(gpu_states) == len(frame_records) == frames
    metrics['nonempty_valid_results'] = all(np.any(np.isfinite(r.displacements)) for r in gpu.results)
    metrics['valid_frames'] = [bool(np.any(np.isfinite(r.displacements))) for r in gpu.results]
    meta = gpu.execution_meta
    metrics['gpu_only'] = all(meta.get(k) == v for k, v in (
        ('actual_backend', 'gpu'), ('planned_backend', 'gpu'), ('gpu_attempted', True),
        ('cpu_fallback', False), ('completed', True)))
    for record, result in zip(frame_records, gpu.results):
        metrics['gpu_only'] &= bool(str(record.get('last_actual_device', '')).startswith('cuda:')
            and '+' not in str(record.get('last_actual_device', ''))
            and record.get('last_cpu_verified_subsets') == 0
            and record.get('selected_backend') == 'cuda-fused'
            and float(record.get('last_kernel_ms', 0)) > 0)
        metrics['gpu_points'] += int(result.correlation.size)
    for a, b in zip(cpu.results, gpu.results):
        for field, key in RESULT_FIELDS.items():
            _compare_array(getattr(a, field, None), getattr(b, field, None), metrics, key)
    for a, b in zip(cpu_states, gpu_states):
        for field in STATE_FLOAT:
            _compare_array(a[field], b[field], metrics, 'state_position_px')
        warp_a, warp_b = a['_carry_warp'], b['_carry_warp']
        _compare_array(None if warp_a is None else warp_a[:, :2],
                       None if warp_b is None else warp_b[:, :2], metrics, 'displacement_px')
        _compare_array(None if warp_a is None else warp_a[:, 2:6],
                       None if warp_b is None else warp_b[:, 2:6], metrics, 'affine')
        # A quadratic warp's second derivatives, times the subset half width.
        second_a = None if warp_a is None or warp_a.shape[1] <= 6 else warp_a[:, 6:] * half
        second_b = None if warp_b is None or warp_b.shape[1] <= 6 else warp_b[:, 6:] * half
        if warp_a is not None and warp_b is not None and warp_a.shape != warp_b.shape:
            metrics['shapes_equal'] = False
        else:
            _compare_array(second_a, second_b, metrics, 'second_order')
        _compare_array(a['_carry_score'], b['_carry_score'], metrics, 'correlation')
        for field in STATE_DECISIONS:
            metrics['state_decisions_equal'] &= bool(
                (a[field] is None and b[field] is None)
                or (a[field] is not None and b[field] is not None and np.array_equal(a[field], b[field])))
        metrics['reference_crops_equal'] &= a['templates'] == b['templates']
        metrics['gmc_diagnostics_equal'] &= a['gmc'] == b['gmc']
    if gpu_states and gpu_states[-1]['_a_lost'] is not None:
        metrics['final_lost_count'] = int(np.count_nonzero(gpu_states[-1]['_a_lost']))
        metrics['final_fail_max'] = int(np.max(gpu_states[-1]['_a_fail']))
    return metrics


def run_case(case_id, identity):
    rows, failures = [], []
    for name, params, reference, frames, roi in variants(case_id):
        metrics = {key: False for key in REQUIRED_FLAGS}
        record = {}
        try:
            cpu, cs, _, cpu_s = _run(params, reference, frames, roi, 'cpu')
            gpu, gs, records, gpu_s = _run(params, reference, frames, roi, 'required')
            metrics = compare(cpu, gpu, cs, gs, records, len(frames),
                              half=int(params.subset_size) // 2)
            metrics.update(cpu_seconds=cpu_s, gpu_seconds=gpu_s)
            metrics['source_unchanged'] = ge._product_integration_hash(ROOT) == identity['product_integration_hash'] and ge._expected_runtime_identity(ROOT) == identity['worker_identity']
            record = gpu.execution_meta.get('provider_record', {})
            if not metrics_pass(metrics, icgn=params.subpixel_method == 'icgn',
                                expected_valid_frames=expected_frame_validity(case_id, name)):
                failures.append(name + ': comparison failed')
        except Exception as exc:
            failures.append(name + ': ' + type(exc).__name__)
            traceback.print_exc()
        rows.append({'name': name, 'icgn': params.subpixel_method == 'icgn',
                     'metrics': metrics, 'provider_record': record,
                     'input_sha256': [_digest(reference), *[_digest(a) for a in frames]]})
    return {'schema_version': 1, 'case_id': case_id, 'case': case_spec(case_id),
            'created_at': datetime.now(timezone.utc).isoformat(), **identity,
            'passed': not failures, 'failures': failures, 'variants': rows,
            'metrics': {'cpu_seconds': sum(r['metrics'].get('cpu_seconds', 0) for r in rows),
                        'gpu_seconds': sum(r['metrics'].get('gpu_seconds', 0) for r in rows)}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--qualification-session', required=True)
    cases = (*ge._QUALIFICATION_STATEFUL_CASES, *ge._QUALIFICATION_QUADRATIC_CASES,
             *ge._QUALIFICATION_EXTENSION_CASES)
    parser.add_argument('--case', action='append', choices=cases)
    args = parser.parse_args()
    directory = _matrix_directory(args.output_dir)
    identity = _matrix_identity(args.qualification_session)
    passed = True
    for case in args.case or cases:
        report = run_case(case, identity)
        _matrix_write_report(directory, report)
        print(case, 'PASS' if report['passed'] else 'FAIL', report['failures'], flush=True)
        passed &= report['passed']
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
