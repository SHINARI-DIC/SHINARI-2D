"""New reference modes require their own real-GPU qualification evidence."""
import copy
import pytest
from src.core import gpu_execution as ge
from scripts.gpu_qualification.qualify_reference_modes import _params
from tests.test_gpu_capabilities import _record
from tests.test_gpu_qualification_record import _extension_payload, _load_recorder


@pytest.mark.parametrize('capability', (*ge._GPU_STATEFUL_KEYS, *ge._GPU_QUADRATIC_STATEFUL_KEYS))
def test_reference_mode_key_and_case_are_distinct(capability):
    params = _params(capability)
    assert ge.gpu_capability_key(params) == capability
    cases = [name for name, key in ge._QUALIFICATION_CASE_CAPABILITY.items() if key == capability]
    assert len(cases) == 1 and cases[0].startswith('X')
    record = _record()
    record['cases'][cases[0]]['passed'] = False
    record['capabilities'][capability] = False
    # The quadratic IC-GN key of an affine route also needs the affine key.
    pair = capability.replace('icgn:', 'quadratic:icgn:') if (
        'icgn:' in capability and 'quadratic:' not in capability) else None
    if pair is not None:
        record['capabilities'][pair] = False
    # Progressive analysis with the incremental initial guess also needs the
    # carry-over key of the same solver (schema 10).
    combinations = {'progressive:' + key for key in (capability, pair)
                    if key is not None and key.startswith('carryover:')
                    and not key.startswith('carryover:gmc:')}
    for key in combinations:
        record['capabilities'][key] = False
    assert ge._validate_qualification_manifest_shape(record) == 'final'
    assert not ge._qualification_covers(record, params)
    assert {key for key, value in record['capabilities'].items() if not value} == (
        {capability} if pair is None else {capability, pair}) | combinations
    base = next(v for v in ge._GPU_BASE_METHODS if capability.endswith(v))
    assert record['capabilities'][base]


def test_schema6_cannot_authorize_reference_updates():
    record = _record()
    record['schema_version'] = 6
    with pytest.raises(ValueError, match='schema'):
        ge._validate_qualification_manifest_shape(record)


@pytest.mark.parametrize('case', ['E-dtype', 'E-capacity', 'E-fallback',
                                  'E-capacity-quadratic', 'E-fallback-quadratic'])
def test_extension_evidence_gates_applicable_methods(case):
    record = _record()
    record['cases'][case]['passed'] = False
    if case.endswith('-quadratic'):
        # The quadratic cases gate only the quadratic keys.
        expected = {key: 'quadratic:' not in key for key in ge.GPU_CAPABILITY_KEYS}
    else:
        expected = {key: case == 'E-fallback' and 'icgn:' not in key for key in ge.GPU_CAPABILITY_KEYS}
    assert ge._qualification_expected_capabilities(record['cases']) == expected


@pytest.mark.parametrize('case', [*ge._QUALIFICATION_STATEFUL_CASES, *ge._QUALIFICATION_QUADRATIC_CASES,
                                  *ge._QUALIFICATION_EXTENSION_CASES])
def test_extension_recorder_requires_exact_variant_contract(case):
    recorder = _load_recorder()
    source = {'product_integration_hash': 'a'*64, 'worker_identity': {}, 'product_environment': {}}
    runtime = {'test': True}
    candidate = {**source, 'runtime_fingerprint': runtime}
    payload = _extension_payload(case, source=source, runtime=runtime, token='b'*32)
    assert recorder._extension_report_passed(case, payload, candidate, 'b'*32)
    damaged = copy.deepcopy(payload)
    damaged['variants'] = damaged['variants'][:-1]
    with pytest.raises(ValueError, match='variants'):
        recorder._extension_report_passed(case, damaged, candidate, 'b'*32)


@pytest.mark.parametrize('damage', ['cpu', 'state', 'crop', 'mask', 'source', 'missing', 'solver', 'tolerance', 'nan', 'session'])
def test_extension_cannot_self_report_a_pass(damage):
    recorder = _load_recorder()
    source = {'product_integration_hash': 'a'*64, 'worker_identity': {}, 'product_environment': {}}
    candidate = {**source, 'runtime_fingerprint': {}}
    payload = _extension_payload('X12', source=source, runtime={}, token='b'*32)
    row = payload['variants'][0]
    if damage == 'cpu': row['provider_record']['last_actual_device'] = 'cpu'
    elif damage == 'state': row['metrics']['state_decisions_equal'] = False
    elif damage == 'crop': row['metrics']['reference_crops_equal'] = False
    elif damage == 'mask': row['metrics']['finite_masks_equal'] = False
    elif damage == 'source': row['metrics']['source_unchanged'] = False
    elif damage == 'missing': row['metrics']['valid_frames'] = [False]*6
    elif damage == 'solver': row['icgn'] = False
    elif damage == 'tolerance': row['metrics']['displacement_px'] = .03001
    elif damage == 'nan': row['metrics']['correlation'] = float('nan')
    else: payload['qualification_session'] = 'c'*32
    with pytest.raises(ValueError):
        recorder._extension_report_passed('X12', payload, candidate, 'b'*32)


def test_intentional_loss_requires_the_fixed_frame_pattern():
    from scripts.gpu_qualification.extension_contract import expected_frame_validity
    assert expected_frame_validity('E-fallback', 'adaptive-bspline3') == [False, False, False]
    assert expected_frame_validity('E-fallback', 'fixed-bspline3') == [True, True, True]
