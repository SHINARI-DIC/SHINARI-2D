"""Fixed-reference arrays retain their recorded baselines exactly.

Parabola and Gaussian keep the synthetic T1 arrays of 1.5.12. IC-GN matches
all subset pixels since 1.18.1 (up to 1.18.0 it matched the inner
(ss-2) x (ss-2) pixels), so its T1 arrays and numerical traces are compared
with baselines recorded by 1.18.1. The historical files are unchanged; their
IC-GN entries document the earlier matcher.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters
from tests.native_input_support import speckle_series, to_uint8


BASE_COMMIT = '19034ebb5be5432ebcd3be9bc6a26322175be32a'
# The 1.18.1 IC-GN baselines were recorded on this commit plus the 1.18.1 change.
ICGN_BASE_COMMIT = '3eff6a257380628eec0d4965ff65531e3f6acae6'
SHIFTS = [(0.3, -0.2), (0.7, .45), (1.25, -.6), (2.5, 1.1), (4.2, -2.3)]
FIELDS = ('displacements', 'correlation', 'exx', 'eyy', 'exy', 'grid_x', 'grid_y')
CASES = [(kind, method, False) for kind in ('t1u8', 't1f32')
         for method in ('parabola', 'gaussian', 'icgn')]
CASES += [('t1u8', 'parabola', True), ('t1u8', 'icgn', True)]
ICGN_CASES = [case for case in CASES if case[1] == 'icgn']


def array_identity(value):
    array = np.asarray(value)
    return {
        'dtype': array.dtype.str,
        'shape': list(array.shape),
        'sha256': hashlib.sha256(array.tobytes(order='C')).hexdigest(),
        'nan_mask_sha256': hashlib.sha256(np.isnan(array).tobytes(order='C')).hexdigest(),
    }


def t1_arrays(kind, method, gmc):
    """Yield ``(key, array)`` of the fixed-reference T1 pipeline."""
    reference, currents = speckle_series(20261022, 256, 192, SHIFTS)
    assert len(currents) == len(SHIFTS) == 5
    convert = ((lambda a: to_uint8(a, 128., 40.)) if kind == 't1u8'
               else (lambda a: (128. + 40. * a).astype(np.float32)))
    params = DICParameters(
        subset_size=21, step_size=12, search_range=10,
        subpixel_method=method, icgn_interp='bspline5',
        global_motion_comp=gmc, extra={'intensity_mode': 'native'},
    )
    assert not params.update_reference and not params.adaptive_reference
    engine = DICEngine(params)
    try:
        engine.set_reference_image(convert(reference), (40, 30, 176, 132))
        for index, current in enumerate(currents):
            result = engine.process_frame(convert(current))
            for name in FIELDS:
                yield f'{kind}|fixed|{method}|gmc{int(gmc)}|{index}|{name}', getattr(result, name)
    finally:
        engine.close()


def _load(name):
    return json.loads(Path(__file__).with_name(name).read_text(encoding='utf-8'))


def _icgn_baseline(name, count):
    baseline = _load(name)
    assert baseline['base_commit'] == ICGN_BASE_COMMIT
    assert baseline['version'] == '1.18.1'
    assert baseline['array_count'] == len(baseline['arrays']) == count
    return baseline


@pytest.mark.parametrize('kind,method,gmc', CASES)
def test_fixed_reference_matches_recorded_t1_arrays(kind, method, gmc):
    historical = _load('fixed_reference_t1_baseline.json')
    assert historical['source_commit'] == BASE_COMMIT
    assert historical['array_count'] == len(historical['arrays']) == 280
    expected_keys = {
        f'{image_kind}|fixed|{interpolation}|gmc{int(compensation)}|{index}|{field}'
        for image_kind, interpolation, compensation in CASES
        for index in range(5) for field in FIELDS
    }
    assert set(historical['arrays']) == expected_keys
    if method == 'icgn':
        baseline = _icgn_baseline('fixed_reference_t1_icgn_1181_baseline.json', 105)
        assert set(baseline['arrays']) == {key for key in expected_keys if '|icgn|' in key}
        arrays = baseline['arrays']
    else:
        arrays = historical['arrays']
    for key, value in t1_arrays(kind, method, gmc):
        assert array_identity(value) == arrays[key], key


@pytest.mark.parametrize('interpolation', ('bspline3', 'bspline5'))
def test_fixed_reference_retains_recorded_icgn_outputs_and_numerical_samples(interpolation):
    from tests.fixed_icgn_history_support import collect_fixed_case

    historical = _load('fixed_reference_icgn_1626_baseline.json')
    assert historical['source_commit'] == '2e55b9fa421c6f3aed21896b96c8609bd459ff3e'
    baseline = _icgn_baseline('fixed_reference_icgn_1181_baseline.json', 47)
    inputs = {'input/reference', 'input/current0', 'input/current1'}
    expected_keys = set(inputs)
    for mode in ('bspline3', 'bspline5'):
        expected_keys.update(f'{mode}/frame{index}/{field}'
                             for index in range(2) for field in FIELDS)
        expected_keys.update(f'{mode}/refine/sample{index}/{field}'
                             for index in range(3) for field in ('coordinates', 'values'))
        expected_keys.update({f'{mode}/refine/returned', f'{mode}/refine/ok'})
    assert set(baseline['arrays']) == set(historical['arrays']) == expected_keys
    # The input images are those of 1.6.26; only the matcher changed.
    for key in inputs:
        assert baseline['arrays'][key] == historical['arrays'][key], key
    actual = collect_fixed_case(interpolation)
    selected = {key: value for key, value in baseline['arrays'].items()
                if key in inputs or key.startswith(interpolation + '/')}
    assert set(actual) == set(selected)
    for key, value in actual.items():
        assert array_identity(value) == selected[key], key
