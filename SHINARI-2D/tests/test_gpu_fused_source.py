"""CPU-only contracts for the fused CUDA source; no CUDA execution."""
import hashlib
import inspect
import re
import numpy as np
import pytest
from src.gpu_worker.shinari_gpu_zncc import fused_backend as fb
from src.gpu_worker.shinari_gpu_zncc.contracts import ZNCCGeometry as G


def src(s,r,tx,unroll):
    return fb._kernel_source(G(s,r), tile_width=tx, track_top_two=False,
        min_window_variance_fraction=1.0e-4, min_safe_peak_correlation=0.5,
        unroll_corr_at=unroll)


def test_kernel_source_has_one_float32_form():
    for source in (src(21,12,4,True),src(9,45,8,True)):
        for removed in ('CURRENT_IS_UINT8','USE_PATCH_OFFSET','MIN_WINDOW_VARIANCE_SUM','typedef unsigned char'):
            assert removed not in source
        for required in ('typedef float current_scalar_t;',
            '#define MIN_WINDOW_VARIANCE_FRACTION 1.000000000e-04f',
            'templates + (size_t)subset * NPIX',
            'variance < MIN_WINDOW_VARIANCE_FRACTION * sum_sq',
            'shared_value[0] / (float)valid_count'):
            assert source.count(required)==1


def test_corr_at_unroll_is_switchable():
    yes,no=src(21,12,4,True),src(21,12,4,False)
    assert yes.count('#pragma unroll')-no.count('#pragma unroll')==2
    def normalize(s):
        return '\n'.join(line for line in s.splitlines() if line.strip() and '#pragma unroll' not in line)
    assert normalize(yes)==normalize(no)


def test_matcher_unrolls_only_small_subsets():
    source=inspect.getsource(fb.CupyFusedZNCCMatcher.__init__)
    assert len(re.findall(r'unroll_corr_at\s*=\s*\(?\s*geometry\.subset_size\s*<=\s*21',source))==1


def test_low_texture_rule():
    assert fb.window_is_low_texture(.000099,1.) is True
    assert fb.window_is_low_texture(.0001,1.) is False
    assert fb.window_is_low_texture(0.,1.) is False
    assert fb.window_is_low_texture(-1.,1.) is False
    assert fb.window_is_low_texture(9.9,100000.) is True
    assert fb.window_is_low_texture(10.,100000.) is False


def test_options_have_only_the_dimensionless_threshold():
    options=fb.FusedZNCCOptions()
    assert options.min_window_variance_fraction==1.0e-4
    assert not hasattr(options,'min_template_std')
    assert not hasattr(options,'min_window_std')
    for value in (1.,-.1):
        with pytest.raises(ValueError): fb.FusedZNCCOptions(min_window_variance_fraction=value)


def test_configuration_rule_is_float32_and_512_threads():
    for geometry,dtype,threads in [(G(9,45),'float32',512),(G(105,1),'float32',512),(G(17,50),np.float32,512)]:
        assert fb.is_fused_configuration_qualified(geometry,dtype,threads) is True
    for dtype,threads in [('uint8',512),('float32',256),('float64',512)]:
        assert fb.is_fused_configuration_qualified(G(17,50),dtype,threads) is False
    assert not hasattr(fb,'QUALIFIED_FUSED_CONFIGURATIONS')


def test_fused_kernel_source_hashes():
    expected = {(21, 12, 4, True): '417dcbbd18c96717dc2391426a6362de406c8c225c2e4f0c578e927a44bd6c19', (9, 45, 8, True): 'f8b115a6106c010d2762b818fddf78d8b22c60e05b6757dda5abf08eafb692f6', (41, 20, 4, False): 'eaca05847c0939603556fa13483af678384ee1c9fa31e46b65d832c198f38d9e'}
    for config,wanted in expected.items():
        assert hashlib.sha256(src(*config).encode('utf-8')).hexdigest()==wanted
