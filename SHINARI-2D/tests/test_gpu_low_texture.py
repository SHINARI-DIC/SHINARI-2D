"""CUDA low-variance regression; synthetic inputs and CPU oracle only in tests."""
import os
import numpy as np
import pytest
from src.gpu_worker.shinari_gpu_zncc import fused_backend as fb
from src.gpu_worker.shinari_gpu_zncc.contracts import ZNCCGeometry
from src.gpu_worker.shinari_gpu_zncc.patch_correlation import correlate_patch_pairs

GPU=pytest.mark.skipif(os.environ.get('SHINARI_TEST_CUDA')!='1',reason='explicit CUDA run required')


def test_stable_source_covers_scalar_and_tiled_candidates_without_cpu_fallback():
    source=fb._kernel_source(ZNCCGeometry(25,50),tile_width=4,track_top_two=False,
        min_window_variance_fraction=1e-4,min_safe_peak_correlation=.5,unroll_corr_at=False)
    assert 'needs_stable_corr(sum, sum_sq)' in source
    assert 'needs_stable_corr(sum[j], sum_sq[j])' in source
    assert 'const double anchor' in source and '10.0 * 1.1920928955078125e-7' in source


def expected(reference,current,ss,sr,center):
    import cv2
    x,y=center;h=ss//2
    patch=current[y-h-sr:y+h+sr+1,x-h-sr:x+h+sr+1]
    template=reference[y-h:y+h+1,x-h:x+h+1]
    res=cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)
    _,score,_,(px,py)=cv2.minMaxLoc(res)
    cross=res[[py,py,py,max(0,py-1),min(2*sr,py+1)],
              [px,max(0,px-1),min(2*sr,px+1),px,px]]
    return (px,py),score,cross


@GPU
@pytest.mark.parametrize('storage',['shared','global'])
@pytest.mark.parametrize('kind',['nearflat','constant_window','high_dc_normalized','constant_template'])
def test_low_variance_matches_cpu_with_cuda_only(storage,kind):
    rng=np.random.default_rng(20261024)
    reference=rng.normal(0,1,(128,128)).astype(np.float32)
    current=reference.copy()
    if kind=='constant_template':
        reference[:]=np.float32(1.0)
    else:
        current[34:94,34:94]=np.float32(2.8)
        if kind!='constant_window':
            current[34:94,34:94]+=rng.normal(0,.003,(60,60)).astype(np.float32)
    if kind=='high_dc_normalized':
        # Native high-DC float32 values use one reference-derived centering and
        # power-of-two scaling before the worker, just as the product does.
        reference=(np.float32(1e4)+reference).astype(np.float32)
        current=(np.float32(1e4)+current).astype(np.float32)
        offset=np.float32(np.rint(reference.mean(dtype=np.float64)))
        reference=(reference-offset)*np.float32(64)
        current=(current-offset)*np.float32(64)
    wanted=expected(reference,current,33,15,(71,71))
    with fb.CupyFusedZNCCMatcher(reference,np.array([[71.,71.]]),ZNCCGeometry(33,15),
        options=fb.FusedZNCCOptions(patch_storage=storage)) as matcher:
        got=matcher.match(current)
        scored=matcher.score_seeded_positions(current,np.zeros((1,2)),np.array([wanted[0]]),np.ones(1,bool))
        assert got.actual_device=='cuda:0' and got.cpu_verified_subsets==0
        assert (got.peak_x[0],got.peak_y[0])==wanted[0]
        np.testing.assert_allclose(got.score,[wanted[1]],rtol=0,atol=1e-5)
        np.testing.assert_allclose(got.cross[0],wanted[2],rtol=0,atol=1e-5)
        assert scored[0]==got.cross[0,0]


@GPU
def test_constant_slot_preparation_and_rectangular_maps():
    import cv2
    from src.gpu_worker.shinari_gpu_zncc.stateful_store import CupySlotStore
    raw=np.full((2,25,25),np.float32(1.1))
    raw[1,0,0]=np.nan
    store=CupySlotStore(2,25,prepare_icgn=False)
    try:
        store.stage(np.array([0,2],np.int64),raw,np.zeros((2,4,25),np.float32),
                    np.zeros(2,np.uint8));store.fence()
        values=store.zncc_rows(np.array([0,2],np.int64))
        for k in ('template_norm','template_sum','template_inv_norm'):
            assert values[k].get()[0]==0
        assert np.isnan(values['template_inv_norm'].get()[1])
    finally:
        store.close()
    patch=np.random.default_rng(2).normal(size=(2,27,27)).astype(np.float32)
    maps=correlate_patch_pairs(patch,raw)
    for i in range(2):
        assert maps[i].tobytes()==cv2.matchTemplate(patch[i],raw[i],cv2.TM_CCOEFF_NORMED).tobytes()


def test_roundoff_dependent_constant_reference_fails_before_matching(monkeypatch):
    import cv2
    from src.gpu_worker.shinari_gpu_zncc.errors import UnsupportedWorkloadError
    def forbidden(*args,**kwargs):
        raise AssertionError('CPU image correlation is forbidden')
    monkeypatch.setattr(cv2,'matchTemplate',forbidden)
    with pytest.raises(UnsupportedWorkloadError) as caught:
        fb.validate_constant_template_statistics(np.full((1,33,33),np.float32(1.1)))
    assert caught.value.code=='constant_template_roundoff'
    fb.validate_constant_template_statistics(np.full((1,25,25),np.float32(1.1)))
    fb.validate_constant_template_statistics(np.full((1,33,33),np.float32(1.0)))


@GPU
def test_roundoff_constant_gate_covers_fixed_store_and_patch_maps():
    from src.gpu_worker.shinari_gpu_zncc.errors import UnsupportedWorkloadError
    from src.gpu_worker.shinari_gpu_zncc.stateful_store import CupySlotStore
    raw=np.full((1,33,33),np.float32(1.1))
    with pytest.raises(UnsupportedWorkloadError,match='roundoff-dependent'):
        fb.CupyFusedZNCCMatcher(np.full((64,64),np.float32(1.1)),
            np.array([[32.,32.]]),ZNCCGeometry(33,1))
    store=CupySlotStore(1,33,prepare_icgn=False)
    try:
        with pytest.raises(UnsupportedWorkloadError,match='roundoff-dependent'):
            store.stage(np.array([0],np.int64),raw,np.zeros((1,4,33),np.float32),
                        np.zeros(1,np.uint8))
        assert store._pending is None
    finally:
        store.close()
    with pytest.raises(UnsupportedWorkloadError,match='roundoff-dependent'):
        correlate_patch_pairs(np.ones((1,35,35),np.float32),raw)
