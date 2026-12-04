"""Fixed acceptance contract for reference modes and expanded GPU conditions.

The displacement, correlation, strain and Jacobian limits, and the IC-GN affine and state-position limits, are the product self-check limits (``TOLERANCE_DEFAULTS`` in scripts/gpu_selfcheck.py); the ZNCC affine and state-position limits and the IC-GN second-order limit are set here. State
decisions (reference crops, failures, loss and GMC acceptance) must agree
exactly; numerical tolerances never excuse a different state transition.

The second derivatives of a quadratic IC-GN warp (1/px) are compared as
``second_order``: the largest CPU/GPU difference times the subset half width
h (pixels). A second derivative changes the displacement gradient by that
amount between the subset centre and its edge, so h times its difference is
a gradient difference and has the gradient limit (``affine``). For the
reference-mode fixtures (subset 21, h = 10) a difference of 4e-4 /px
reaches the limit 0.004. Only the carry-over keeps second derivatives in
its state (``_carry_warp``); runs without a carried quadratic warp report 0,
and their second derivatives act through the displacement, strain and
gradient differences.
"""
from src.core.gpu_execution import (
    _QUALIFICATION_CASE_CAPABILITY, _QUALIFICATION_QUADRATIC_CASES,
    _QUALIFICATION_STATEFUL_CASES,
)

EXTENSION_LIMITS = {
    'zncc': {'displacement_px': .2, 'correlation': .002, 'strain': .005,
             'jacobian': .005, 'affine': .004, 'state_position_px': .001},
    'icgn': {'displacement_px': .03, 'correlation': .002, 'strain': .008,
             'jacobian': .008, 'affine': .004, 'second_order': .004,
             'state_position_px': .03},
}
REQUIRED_FLAGS = ('shapes_equal', 'finite_masks_equal', 'state_decisions_equal',
                  'reference_crops_equal', 'gmc_diagnostics_equal', 'gpu_only',
                  'source_unchanged', 'complete_frames', 'nonempty_valid_results')


def case_spec(case_id):
    if case_id in _QUALIFICATION_STATEFUL_CASES or case_id in _QUALIFICATION_QUADRATIC_CASES:
        capability = _QUALIFICATION_CASE_CAPABILITY[case_id]
        # The quadratic keys run on frames with a curved displacement field.
        fixture = ('reference-modes-quadratic-v1' if case_id in _QUALIFICATION_QUADRATIC_CASES
                   else 'reference-modes-v1')
        return {'fixture': fixture, 'capability': capability,
                'seed': 20261023, 'size': 160, 'subset': 21, 'search': 8,
                'step': 24, 'frames': 6, 'dtype': 'uint8'}
    if case_id == 'E-dtype':
        return {'fixture': 'input-types-v1', 'variants': [
            'uint16-native', 'float32-native', 'float64-native',
            'uint8-eightbit', 'float32-preprocess', 'nonfinite-outside-roi',
            'nonfinite-inside-search'],
            'seed': 20261023, 'frames': 3}
    if case_id == 'E-capacity':
        return {'fixture': 'device-global-workspace-v1', 'variants': [
            'parabola-41-64', 'icgn-bspline3-151-1', 'icgn-bspline5-151-1'],
            'seed': 20261023, 'frames': 2}
    if case_id == 'E-fallback':
        return {'fixture': 'rejected-icgn-parabola-v1', 'variants': [
            'fixed-bspline3', 'fixed-gmc-bspline5', 'adaptive-bspline3',
            'adaptive-gmc-bspline5', 'sequential-bspline3', 'sequential-gmc-bspline5',
            'carryover-bspline3', 'carryover-gmc-bspline5'],
            'seed': 20261023, 'frames': 3}
    # The quadratic keys' own cases (the same fixtures): the quadratic kernel
    # in device-global sample storage, and rejected quadratic points with the
    # parabolic fallback. Only the quadratic keys require them.
    if case_id == 'E-capacity-quadratic':
        return {'fixture': 'device-global-workspace-v1', 'variants': [
            'icgn-quadratic-bspline5-151-1'],
            'seed': 20261023, 'frames': 2}
    if case_id == 'E-fallback-quadratic':
        return {'fixture': 'rejected-icgn-parabola-v1', 'variants': [
            'fixed-quadratic-bspline3', 'carryover-gmc-quadratic-bspline5'],
            'seed': 20261023, 'frames': 3}
    raise ValueError('unknown GPU extension case')


def metrics_pass(metrics, *, icgn, expected_valid_frames=None):
    if not isinstance(metrics, dict):
        return False
    import math
    limits = EXTENSION_LIMITS['icgn' if icgn else 'zncc']
    return bool(
        all(metrics.get(key) is True for key in REQUIRED_FLAGS
            if key != 'nonempty_valid_results' or expected_valid_frames is None)
        and (expected_valid_frames is None or (
            isinstance(metrics.get('valid_frames'), list)
            and all(type(v) is bool for v in metrics['valid_frames'])
            and metrics['valid_frames'] == expected_valid_frames))
        and all(type(metrics.get(key)) in (float, int)
                and math.isfinite(metrics[key]) and 0 <= metrics[key] <= limit
                for key, limit in limits.items())
        and all(type(metrics.get(key)) in (float, int)
                and math.isfinite(metrics[key]) and metrics[key] >= 0
                for key in ('cpu_seconds', 'gpu_seconds'))
        and type(metrics.get('gpu_frames')) is int and metrics['gpu_frames'] > 0
        and type(metrics.get('gpu_points')) is int and metrics['gpu_points'] > 0
    )


def variant_uses_icgn(case_id, name):
    if case_id == 'E-dtype':
        return not name.startswith('nonfinite')
    return ('icgn' in name) or case_id.startswith('E-fallback')


def expected_frame_validity(case_id, name):
    # Adaptive IC-GN intentionally does not use the ordinary parabolic
    # fallback. With rejection=1 neither seed is accepted: each frame is missing,
    # and the third consecutive failure marks the point permanently lost.
    if case_id.startswith('E-fallback') and name.startswith('adaptive'):
        return [False, False, False]
    return [True] * case_spec(case_id)['frames']
